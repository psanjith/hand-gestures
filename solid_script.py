"""Write a word in the air, then cast it.

pinch thumb and index = write, open the pinch = lift the pen
hold an open hand still = cast, push the open hand forward = throw,
hold thumbs up = clear
Keys: k = calibrate the pinch, c = cast, t = throw, x = clear, z = undo last stroke, q = quit
"""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from air_text import read_word, render_ink
from features import normalize
from solid_letters import SolidWord

WRIST, THUMB_TIP, INDEX_BASE, INDEX_TIP, MIDDLE_BASE, PINKY_BASE = 0, 4, 5, 8, 9, 17
# Thumb-index gap in hand lengths when (touching, apart), before calibration.
# The 3D estimate reads high even when the tips touch, so each view has its own.
FLAT_RANGE, SOLID_RANGE = (0.15, 0.85), (0.40, 0.95)
# Below, gaps are rescaled: 0 = your touching gap, 1 = your apart gap.
PINCH_CLOSE, PINCH_OPEN = 0.35, 0.60
PINCH_FILE = Path("pinch.json")  # thresholds fitted to your hand
INDEX_REACH = 1.05  # index tip must be this much further from the wrist than its knuckle
OPENING = 0.18  # gap growth that marks ink as removable if the pen then lifts
CLOSE_FRAMES = 2  # frames the pinch must be closed before the pen goes down
HOLD = {"five": 20, "thumbs_up": 15}  # frames a gesture must last; others use 3
LIFT_FRAMES = 3  # frames the pinch must be open before the pen lifts
LOST_FRAMES = 8  # frames the hand may vanish mid-stroke
MAX_TRIM = 8  # most points removed from the end of a stroke
PUSH_TIME, PUSH_GROWTH = 0.6, 1.3  # hand must look 30% bigger within this many seconds
CASTS = Path("casts")  # the ink of each cast, for checking misread words
FONT = cv2.FONT_HERSHEY_SIMPLEX


class GestureHold:
    """Only accept a gesture once it has lasted several frames."""

    def __init__(self):
        self.stable, self.last, self.count = None, None, 0

    def update(self, raw):
        """Return True on the frame the accepted gesture changes."""
        self.count = self.count + 1 if raw == self.last else 1
        self.last = raw
        if raw != self.stable and self.count >= HOLD.get(raw, 3):
            self.stable = raw
            return True
        return False


class Pinch:
    """Decides whether thumb and index are touching."""

    def __init__(self):
        self.close, self.open = PINCH_CLOSE, PINCH_OPEN
        self.ranges = [FLAT_RANGE, SOLID_RANGE]
        if PINCH_FILE.exists():
            saved = json.loads(PINCH_FILE.read_text())
            if isinstance(saved, dict):  # older files held a plain list
                self.ranges = saved["ranges"]
        self.palm, self.count, self.low = 0.0, 0, 0.0

    def measure(self, flat, solid):
        """Thumb-index gap in hand lengths, as seen (flat view, 3D estimate)."""
        def dist(p, a, b):
            return np.linalg.norm(p[a] - p[b])

        def palm(p):
            return max(dist(p, WRIST, MIDDLE_BASE), dist(p, INDEX_BASE, PINKY_BASE), 1e-6)
        # The palm looks shorter when it tilts, so let its size shrink slowly.
        self.palm = max(palm(flat), 0.98 * self.palm)
        return (dist(flat, THUMB_TIP, INDEX_TIP) / self.palm,
                dist(solid, THUMB_TIP, INDEX_TIP) / palm(solid))

    def gap(self, views):
        """Rescaled gap. The larger view wins: both must agree the tips touch."""
        return max((v - r[0]) / (r[1] - r[0])
                   for v, r in zip(views, self.ranges) if r is not None)

    @staticmethod
    def reaching(solid):
        """False if the index is curled in, where its tip is often a guess."""
        tip = np.linalg.norm(solid[INDEX_TIP] - solid[WRIST])
        return tip > INDEX_REACH * np.linalg.norm(solid[INDEX_BASE] - solid[WRIST])

    def update(self, gap, down, reaching=True):
        """Return (pen should be down, tips are firmly together)."""
        if gap is None:
            self.count = 0
            return False, False
        if not down:
            self.count = self.count + 1 if reaching and gap < self.close else 0
            self.low = max(0.0, gap)
            return self.count >= CLOSE_FRAMES, True
        # Lift only on a clearly open pinch: the gap wobbles as the hand moves.
        # Growth from the tightest recent gap marks where parting began.
        self.low = max(0.0, min(gap, self.low + 0.006))
        return gap < self.open, gap < self.low + OPENING

    def fit(self, touching, apart):
        """Learn each view's range from measured views. Return a message."""
        if min(len(touching), len(apart)) < 20:
            return "Hand not seen for long enough, press k to retry"
        near, far = np.median(touching, axis=0), np.median(apart, axis=0)
        print(f"Calibration (flat, 3D): touching {near.round(2)}, "
              f"apart {far.round(2)}", flush=True)
        # Drop a view that cannot tell the two apart.
        ranges = [[float(a), float(b)] if b - a > 0.2 else None
                  for a, b in zip(near, far)]
        if ranges[0] is None:
            return "Touching and apart looked alike, press k to retry"
        self.ranges = ranges
        PINCH_FILE.write_text(json.dumps({"ranges": ranges}))
        return "Pinch calibrated"


def smooth_stroke(points, step=5.0, sigma=3.0):
    """Even out spacing and wobble, keeping both ends of the stroke in place."""
    p = np.asarray(points, dtype=float)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if along[-1] < 3 * step:
        return p
    at = np.linspace(0, along[-1], int(along[-1] / step) + 1)
    p = np.c_[np.interp(at, along, p[:, 0]), np.interp(at, along, p[:, 1])]
    r = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    # Reflect through the end points so they do not get pulled inwards.
    k = min(r, len(p) - 1)
    p = np.vstack([2 * p[0] - p[k:0:-1], p, 2 * p[-1] - p[-2:-k - 2:-1]])
    p = np.pad(p, ((r - k, r - k), (0, 0)), mode="edge")
    return np.c_[np.convolve(p[:, 0], kernel, "valid"), np.convolve(p[:, 1], kernel, "valid")]


class Push:
    """Notices an open hand moving quickly towards the camera."""

    def __init__(self):
        self.seen = deque()

    def update(self, now, size):
        """size: hand length in pixels, or None when there is no open hand."""
        if size is None:
            self.seen.clear()
            return False
        self.seen.append((now, size))
        while now - self.seen[0][0] > PUSH_TIME:
            self.seen.popleft()
        # Compare with a typical early size so one bad reading is not a push.
        early = [s for t, s in self.seen if now - t > 0.15]
        if len(early) >= 2 and size > PUSH_GROWTH * np.median(early[:3]):
            self.seen.clear()
            return True
        return False


class Pen:
    """Collects smoothed fingertip positions into strokes."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.strokes, self.pending, self.tip, self.down = [], [], None, False

    def move(self, point):
        """Smooth heavily when slow (jitter) and lightly when fast (lag)."""
        point = np.asarray(point, dtype=float)
        if self.tip is None:
            self.tip = point
        else:
            speed = np.linalg.norm(point - self.tip)
            self.tip = self.tip + np.clip(speed / 12, 0.35, 1.0) * (point - self.tip)

    def write(self, sure):
        if not self.down:
            self.strokes.append([])
            self.pending, self.down = [], True
        # Hold back points from uncertain frames. They are kept if writing
        # resumes and dropped if the hand was really changing gesture.
        self.pending.append(tuple(self.tip))
        if sure:
            self.strokes[-1] += self.pending
            self.pending = []
        elif len(self.pending) > MAX_TRIM:
            self.strokes[-1].append(self.pending.pop(0))

    def ink(self):
        """All strokes, including the uncertain end of the current one."""
        if not self.down:
            return self.strokes
        return self.strokes[:-1] + [self.strokes[-1] + self.pending]

    def lift(self, smallest=0):
        """End the stroke, dropping its uncertain end and any stray dots."""
        self.pending, self.down = [], False
        self.strokes = [s for s in self.strokes
                        if len(s) > 1 and np.ptp(s, axis=0).max() >= smallest]

    def undo(self):
        self.lift()
        self.strokes = self.strokes[:-1]


def draw_ink(frame, strokes):
    """Brush-like ink: thin where a stroke starts and ends, thick between."""
    # Blur a quarter-size copy: it looks the same and is much faster.
    h, w = frame.shape[:2]
    lines = [smooth_stroke(s) for s in strokes if len(s) > 1]
    if not lines:
        return frame
    glow = np.zeros((h // 4, w // 4, 3), np.uint8)
    cv2.polylines(glow, [np.int32(p / 4) for p in lines], False, (255, 140, 30), 5, cv2.LINE_AA)
    frame = cv2.add(frame, cv2.resize(cv2.GaussianBlur(glow, (0, 0), 2.3), (w, h)))
    for p in lines:
        ends = np.minimum(np.arange(len(p)), np.arange(len(p))[::-1])
        thick = 3 + 7 * np.minimum(1, ends / 9) + 1.5 * np.sin(np.arange(len(p)) * 0.35)
        q = np.int32(p)
        for a, b, size in zip(q, q[1:], thick):
            cv2.line(frame, tuple(map(int, a)), tuple(map(int, b)), (255, 245, 220),
                     max(2, int(size)), cv2.LINE_AA)
    return frame


class Sparks:
    """Little flecks of light that fall off the fingertips while writing."""

    def __init__(self):
        self.rng, self.live = np.random.default_rng(), []

    def draw(self, frame, now, tip):
        if tip is not None:
            for _ in range(3):
                self.live.append((now, np.array(tip), self.rng.normal(0, 110, 2),
                                  self.rng.uniform(0.3, 0.8), self.rng.uniform(4, 11)))
        self.live = [s for s in self.live if now - s[0] < s[3]]
        for born, start, speed, life, size in self.live:
            t = now - born
            x, y = start + speed * t + np.array([0, 260 * t * t])
            r = size * (1 - t / life)
            star = [(0, -r), (r * 0.25, -r * 0.25), (r, 0), (r * 0.25, r * 0.25),
                    (0, r), (-r * 0.25, r * 0.25), (-r, 0), (-r * 0.25, -r * 0.25)]
            cv2.fillPoly(frame, [np.int32(np.array(star) + (x, y))],
                         (255, 235, 190), cv2.LINE_AA)


def label(frame, text, org, scale=0.7, color=(255, 255, 255)):
    cv2.putText(frame, text, org, FONT, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(frame, text, org, FONT, scale, color, 2, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}. Try --camera 1.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    print(f"Camera offers {cap.get(cv2.CAP_PROP_FPS):.0f} fps", flush=True)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # prefer the newest frame

    model = joblib.load("gesture_model.pkl")
    detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO, num_hands=1,
        min_hand_detection_confidence=0.5, min_tracking_confidence=0.4))

    pen, hold, pinch = Pen(), GestureHold(), Pinch()
    calibrating, touching, apart = None, [], []
    spell, push, sparks = None, Push(), Sparks()
    trace = deque(maxlen=3000)  # raw movement, saved with each cast
    open_frames, fps, previous = 0, 0.0, time.monotonic()
    message, start, stamp, misses = "", time.monotonic(), -1, 0

    while True:
        ret, frame = cap.read()
        if not ret:
            misses += 1
            if misses > 100:
                raise SystemExit("The camera stopped sending frames.")
            time.sleep(0.02)
            continue
        misses = 0
        now = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(now - previous, 1e-3)
        previous = now

        # Detect on the unflipped frame, as the gesture model was trained.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stamp = max(stamp + 1, int((time.monotonic() - start) * 1000))
        results = detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), stamp)

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        raw, gap, reaching, open_hand, size = None, None, False, None, None
        if results.hand_landmarks:
            hand = results.hand_landmarks[0]
            flat = np.array([[(1 - lm.x) * w, lm.y * h] for lm in hand])
            solid = np.array([[lm.x, lm.y, lm.z]
                              for lm in results.hand_world_landmarks[0]])
            views = pinch.measure(flat, solid)
            gap = pinch.gap(views)
            reaching = pinch.reaching(solid)
            before = pen.tip
            # Both tips move as they meet, but the point between them stays put.
            pen.move((flat[THUMB_TIP] + flat[INDEX_TIP]) / 2)
            trace.append([round(now - start, 3), *flat[THUMB_TIP].round(1),
                          *flat[INDEX_TIP].round(1), *np.round(views, 3), int(pen.down)])
            still = before is not None and np.linalg.norm(pen.tip - before) < 0.012 * w

        touching_now, firm = pinch.update(gap, pen.down, reaching)
        if calibrating is not None:
            # 0-2 s get ready, 2-5 s touching, 5-7 s get ready, 7-10 s apart
            t = now - calibrating
            if gap is not None and 2 < t < 5:
                touching.append(views)
            if gap is not None and 7 < t < 10:
                apart.append(views)
            message = (f"TOUCH thumb and index, move around: {5 - t:.0f}" if t < 5
                       else f"Fingers APART, move around: {10 - t:.0f}")
            if t >= 10:
                message = pinch.fit(touching, apart)
                calibrating = None
        elif touching_now:
            open_frames = 0
            # Ink from a loosening pinch is dropped if the pen then lifts.
            pen.write(sure=firm)
        elif pen.down:
            open_frames += 1
            if gap is not None:
                pen.write(sure=False)
            if open_frames >= (LIFT_FRAMES if gap is not None else LOST_FRAMES):
                pen.lift(smallest=0.02 * w)
        elif gap is not None:
            raw = model.predict(normalize(
                np.array([[v for lm in hand for v in (lm.x, lm.y)]])))[0]
            if raw == "five":
                open_hand = flat[MIDDLE_BASE]
                size = max(np.linalg.norm(flat[WRIST] - flat[MIDDLE_BASE]),
                           np.linalg.norm(flat[INDEX_BASE] - flat[PINKY_BASE]))
            if raw == "five" and not still:
                raw = None  # an open hand moving between letters is not a cast
        if gap is None and not pen.down:
            pen.tip = None  # do not smooth from where the hand was last seen
        changed = hold.update(raw)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("k"):
            pen.lift()
            calibrating, touching, apart = now, [], []
        if push.update(now, size) or key == ord("t"):
            if spell:
                spell.throw(time.monotonic())
        if key == ord("z"):
            pen.undo()
        if key == ord("x") or (changed and hold.stable == "thumbs_up"):
            pen.clear()
            message, spell = "", None
        if key == ord("c") or (changed and hold.stable == "five"):
            pen.lift()
            if pen.strokes:
                ink = [smooth_stroke(s) for s in pen.strokes]
                page = render_ink(ink)
                if page is not None:
                    CASTS.mkdir(exist_ok=True)
                    name = CASTS / time.strftime("%Y%m%d-%H%M%S")
                    cv2.imwrite(f"{name}.png", page)
                    Path(f"{name}.json").write_text(json.dumps(
                        {"size": [w, h], "fps": round(fps, 1), "ranges": pinch.ranges,
                         "trace": [[float(v) for v in row] for row in trace]}))
                    print(f"fps {fps:.0f}", flush=True)
                word, known = read_word(ink)
                if word:
                    message = "" if known else f"{word} (unknown spell)"
                    spell = SolidWord(word, ink, (w, h), time.monotonic())
                    pen.clear()
                else:
                    message = "Could not read that"

        if spell:
            frame = spell.draw(frame, time.monotonic(), open_hand)
            if spell.finished(time.monotonic()):
                spell, message = None, ""
        frame = draw_ink(frame, pen.ink())
        sparks.draw(frame, now, pen.tip if pen.down else None)
        if gap is not None:  # show where the tracker thinks both tips are
            for i in (THUMB_TIP, INDEX_TIP):
                cv2.circle(frame, tuple(int(v) for v in flat[i]), 4, (80, 255, 80), -1)
        if pen.tip is not None:
            spot = pen.tip if pen.down or gap is None else flat[INDEX_TIP]
            cv2.circle(frame, tuple(int(v) for v in spot), 8,
                       (255, 200, 80) if pen.down else (180, 180, 180), 2, cv2.LINE_AA)
        state = "WRITING" if pen.down else hold.stable or "-"
        label(frame, f"{state}   pinch gap: {'-' if gap is None else f'{gap:.2f}'}   fps: {fps:.0f}", (15, 35))
        label(frame, "pinch: write  open hand, still: cast  push: throw  thumbs up: clear",
              (15, h - 20), 0.6)
        if message:
            label(frame, message, (15, 90), 1.4, (255, 220, 120))
        cv2.imshow("Air Forge", frame)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
