"""Turns written ink into solid, hand-drawn looking letters that act like the word.

Everything is flat colour with hard-edged shadows and ink outlines. Each kind of
material changes the outline of the letters as well as their colour.
"""
import threading

import cv2
import numpy as np

# Centre lines of our own block alphabet, on a grid 4 wide and 6 tall.
GLYPHS = {
    "A": ["06 02 20 42 46", "04 44"], "B": ["00 06 36 45 44 33 42 41 30 00", "03 33"],
    "C": ["41 30 10 01 05 16 36 45"], "D": ["00 06 26 44 42 20 00"],
    "E": ["40 00 06 46", "03 33"], "F": ["40 00 06", "03 33"],
    "G": ["41 30 10 01 05 16 36 45 43 23"], "H": ["00 06", "40 46", "03 43"],
    "I": ["20 26"], "J": ["40 45 36 16 05"], "K": ["00 06", "40 03 46"],
    "L": ["00 06 46"], "M": ["06 00 23 40 46"], "N": ["06 00 46 40"],
    "O": ["10 30 41 45 36 16 05 01 10"], "P": ["06 00 30 41 42 33 03"],
    "Q": ["10 30 41 45 36 16 05 01 10", "24 46"], "R": ["06 00 30 41 42 33 03", "23 46"],
    "S": ["41 30 10 01 02 13 33 44 45 36 16 05"], "T": ["00 40", "20 26"],
    "U": ["00 05 16 36 45 40"], "V": ["00 26 40"], "W": ["00 16 23 36 40"],
    "X": ["00 46", "40 06"], "Y": ["00 23 40", "23 26"], "Z": ["00 40 06 46"]}

FLARE, FLOW, STAGGER, POP = 0.10, 0.28, 0.06, 0.16  # seconds
REST = 0.30     # how long heavy words hang before they fall
LAUNCH = 0.50   # how long a thrown word takes to leave
REDRAW = 8   # drawings per second for moving materials, like hand animation
MARGIN, FLAME_MARGIN = 3.9, 4.3  # empty space around a letter, in units
DETAIL = 2   # letters are drawn this much larger, then shrunk for clean edges

# kind, then colours (blue, green, red): shadow, middle, light, side, outline
MATERIALS = {
    "steel": ("metal", (128, 104, 88), (186, 168, 152), (250, 246, 238), (84, 64, 52), (38, 26, 22)),
    "iron": ("metal", (72, 66, 64), (112, 106, 104), (196, 192, 188), (46, 40, 40), (20, 16, 16)),
    "brass": ("metal", (38, 104, 168), (72, 164, 224), (190, 236, 255), (24, 62, 112), (14, 26, 48)),
    "stone": ("stone", (104, 112, 122), (146, 156, 166), (190, 200, 208), (70, 76, 88), (34, 36, 44)),
    "wood": ("wood", (48, 88, 142), (82, 134, 192), (128, 180, 228), (34, 60, 102), (18, 30, 54)),
    "ice": ("ice", (222, 176, 120), (244, 218, 176), (255, 252, 244), (190, 132, 76), (120, 70, 34)),
    "fire": ("fire", (30, 50, 214), (24, 128, 250), (120, 232, 255), (22, 24, 140), (20, 14, 84)),
    "water": ("water", (190, 104, 30), (232, 160, 66), (255, 244, 222), (140, 66, 18), (84, 34, 10)),
    "oil": ("water", (26, 18, 20), (54, 40, 44), (214, 176, 190), (16, 10, 12), (4, 2, 2)),
    "bolt": ("bolt", (0, 176, 240), (60, 226, 255), (235, 255, 255), (0, 104, 178), (10, 40, 78)),
    "cloud": ("cloud", (206, 184, 168), (240, 230, 222), (255, 255, 255), (170, 142, 124), (104, 80, 66)),
}
SPELL_MATERIAL = {
    "STEEL": "steel", "SWORD": "steel", "GUARD": "steel", "IRON": "iron",
    "BULLET": "brass", "WOOD": "wood", "ICE": "ice", "FIRE": "fire", "WATER": "water",
    "OIL": "oil", "THUNDER": "bolt", "LIGHT": "bolt", "STORM": "cloud", "AIR": "cloud"}
MOVING = {"fire", "water", "bolt"}


def shift(mask, dx, dy):
    return cv2.warpAffine(mask, np.float32([[1, 0, dx], [0, 1, dy]]), mask.shape[::-1],
                          flags=cv2.INTER_NEAREST)


def grow(mask, r):
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))


def shrink(mask, r):
    return cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))


def wave(n, size, rng):
    """A smooth random line of n values from 0 to 1."""
    knots = rng.random(int(n / size) + 3)
    return np.interp(np.arange(n) / size, np.arange(len(knots)), knots)


def outline(char, unit, kind, tilt, rng):
    """The front of one letter, as a mask."""
    cols, first = (0, 2) if char == "I" else (4, 0)
    pad = int((FLAME_MARGIN if kind == "fire" else MARGIN) * unit)
    mask = np.zeros((int(6 * unit) + 2 * pad, int(cols * unit) + 2 * pad), np.uint8)
    middle = np.array([cols / 2, 3.0])
    turn = np.array([[np.cos(tilt), -np.sin(tilt)], [np.sin(tilt), np.cos(tilt)]])
    heavy, fine = (0.80, 0.62) if char in 'MNW' else (1.08, 0.70)  # busy letters are lighter
    for line in GLYPHS[char]:
        p = np.array([(int(a) - first, int(b)) for a, b in line.split()], float)
        p = ((p - middle) @ turn.T + middle) * unit + pad
        closed = np.allclose(p[0], p[-1])
        normals = []
        for i, (a, b) in enumerate(zip(p, p[1:])):
            along = (b - a) / np.linalg.norm(b - a)
            if kind == "cloud":
                for t in np.arange(0, np.linalg.norm(b - a) + 1, 0.55 * unit):
                    c = a + along * t + rng.normal(0, 0.1 * unit, 2)
                    cv2.circle(mask, tuple(int(v) for v in c),
                               int(unit * rng.uniform(0.62, 0.98)), 255, -1)
                continue
            # Bold uprights and finer crossbars, like a broad brush.
            half = (fine + (heavy - fine) * abs(along[1])) * unit
            across = np.array([-along[1], along[0]]) * half
            normals.append((a, across))
            # Square off the free ends only; joints get a proper corner below.
            if not closed and i == 0:
                a = a - along * half * 0.92
            if not closed and i == len(p) - 2:
                b = b + along * half * 0.92
            cv2.fillPoly(mask, [np.int32([a + across, b + across, b - across, a - across])], 255)
        for i in range(0 if closed else 1, len(normals)):
            (_, n1), (joint, n2) = normals[i - 1], normals[i]
            bend = 1 + n1 @ n2 / (np.linalg.norm(n1) * np.linalg.norm(n2))
            tip = (n1 + n2) / max(bend, 0.75)  # blunt very sharp corners
            for side in (1, -1):
                cv2.fillPoly(mask, [np.int32([joint, joint + side * n1, joint + side * tip,
                                              joint + side * n2])], 255)
    return mask


def reshape(mask, kind, unit, rng, frame):
    """Give the letter the silhouette of its material."""
    h, w = mask.shape
    if kind in ("stone", "ice", "wood"):
        # Redraw the edge from straight cuts, nudging the corners.
        cut, nudge = {"stone": (0.10, 0.09), "ice": (0.08, 0.12), "wood": (0.04, 0.03)}[kind]
        found, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        out = np.zeros_like(mask)
        shapes = []
        for c in found:
            step = max(1, int(unit * (0.9 if kind != "wood" else 1.6)))
            c = cv2.approxPolyDP(c, cut * unit, True)[:, 0].astype(float)
            pts = []
            for a, b in zip(c, np.roll(c, -1, axis=0)):
                n = max(1, int(np.linalg.norm(b - a) / step))
                pts += [a + (b - a) * k / n for k in range(n)]
            shapes.append(np.int32(np.array(pts) + rng.normal(0, nudge * unit, (len(pts), 2))))
        cv2.fillPoly(out, shapes, 255)
        return out
    if kind in ("water", "bolt"):
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        if kind == "water":
            dx = 0.16 * unit * np.sin(ys / unit * 2.2 + frame * 2.1)
            dy = 0.13 * unit * np.sin(xs / unit * 2.0 + frame * 2.1)
        else:  # saw-tooth edges
            saw = lambda v: 2 * np.abs((v % 1) - 0.5) - 0.5
            dx = 0.42 * unit * saw(ys / unit / 1.3 + frame * 0.37)
            dy = 0.30 * unit * saw(xs / unit / 1.5 + frame * 0.37)
        return cv2.remap(mask, xs + np.float32(dx), ys + np.float32(dy), cv2.INTER_NEAREST)
    return mask


def bend(mask, unit, rng, frame, wobble):
    """Curve the letter as if drawn by hand, slightly differently each frame."""
    h, w = mask.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    a, b, c, d = rng.uniform(0, 2 * np.pi, 4)
    lean, flare = rng.uniform(-0.12, 0.12), rng.uniform(0.04, 0.10)
    redraw = np.random.default_rng([int(a * 1e6), frame]).uniform(-0.35, 0.35, 2)
    down = (ys - h / 2) / (3 * unit)  # -1 at the top of the letter, 1 at the bottom
    side = (xs - w / 2) / unit
    dx = (0.13 * np.sin(ys / unit * 0.6 + a) + wobble * np.sin(ys / unit * 2.3 + b + redraw[0])
          + lean * down ** 2 + flare * side * down)  # a wider foot gives it weight
    dy = 0.13 * np.sin(xs / unit * 0.6 + c) + wobble * np.sin(xs / unit * 2.1 + d + redraw[1])
    bent = cv2.remap(mask, xs + np.float32(dx * unit), ys + np.float32(dy * unit),
                     cv2.INTER_LINEAR)
    # Soften, then cut again, so that the outline is smooth and not stepped.
    return np.uint8(cv2.GaussianBlur(bent, (0, 0), max(1.0, 0.05 * unit)) > 127) * 255


def pose(color, alpha, foot, angle, wide, tall):
    """Turn, squash or stretch a drawing about the bottom of the letter."""
    h, w = alpha.shape
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c * wide, -s * tall], [s * wide, c * tall]])
    pivot = np.array([w / 2, foot])
    move = np.float32(np.c_[turn, pivot - turn @ pivot])
    return cv2.warpAffine(color, move, (w, h)), cv2.warpAffine(alpha, move, (w, h))


def flames(mask, reach, unit, rng):
    """Pull the top edges of a mask up into a few big, leaning tongues."""
    n = mask.shape[1]
    tongue, x = np.zeros(n), -rng.uniform(0, 1.2) * unit
    while x < n:  # tongues of uneven width and height, each peaking off centre
        wide, tall, peak = rng.uniform(0.9, 2.0) * unit, rng.uniform(0.35, 1), rng.uniform(0.3, 0.75)
        at = (np.arange(n) - x) / wide
        rise = np.where(at < peak, at / peak, (1 - at) / (1 - peak))
        tongue = np.maximum(tongue, tall * np.clip(rise, 0, 1) ** 1.5)
        x += wide * 0.85
    lean = rng.uniform(-0.35, 0.35)
    out = mask.copy()
    for k in range(1, int(reach) + 1, 3):
        part = mask * (tongue * reach > k)[None].astype(np.uint8)
        out |= shift(part, lean * k + 0.12 * unit * np.sin(k / unit * 3), -k)
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))


def make_letter(char, height, material, seed, frame=0):
    """Return colour, alpha and front face of one drawing of a letter."""
    kind, *colors = MATERIALS[material]
    dark, middle, light, side, ink = [np.array(c, np.float32) for c in colors]
    rng = np.random.default_rng(seed)
    unit = height * DETAIL / 7.6
    tilt = np.radians(rng.uniform(-4, 4))
    face = reshape(outline(char, unit, kind, tilt, rng), kind, unit, rng, frame)
    face = bend(face, unit, rng, frame, 0.05 if kind in MOVING else 0.0)
    redraw = np.random.default_rng([seed, frame])
    base = face
    if kind == "fire":
        face = flames(base, 1.9 * unit, unit, redraw)
    h, w = face.shape
    pen = max(2, int(0.10 * unit))
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)

    color = np.empty((h, w, 3), np.float32)
    color[:] = middle
    d = int(0.26 * unit)
    lower = (face > 0) & (shift(face, -d, -d) == 0)   # edges turned from the light
    upper = (face > 0) & (shift(face, d * 0.6, d * 0.6) == 0)

    def lines(paths, tone, thick):
        for p in paths:
            cv2.polylines(color, [np.int32(p)], False, [float(v) for v in tone], max(1, int(thick)))

    if kind == "metal":
        # A hard horizon, like polished metal reflecting ground and sky.
        horizon = h * 0.54 - 0.16 * (xs - w / 2)
        color[ys > horizon] = dark
        color[np.abs(ys - horizon + 0.22 * unit) < 0.13 * unit] = light
        color[(ys > horizon + 1.9 * unit)] = middle
        color[lower], color[upper] = side * 0.4 + dark * 0.6, light
    elif kind == "stone":
        color[lower], color[upper] = dark, light
        for _ in range(2):  # a crack runs one way, thinning as it goes
            at, way = rng.uniform(0.3, 0.7, 2) * (w, h), rng.uniform(0, 2 * np.pi)
            for k in range(4):
                step = way + rng.uniform(-0.7, 0.7)
                to = at + rng.uniform(0.35, 0.7) * unit * np.array([np.cos(step), np.sin(step)])
                lines([[at, to]], ink, (0.13 - 0.028 * k) * unit)
                at = to
    elif kind == "wood":
        color[lower] = dark
        rows = int(h / (0.62 * unit))
        for r in range(rows):  # long wandering grain lines with gaps
            x = np.arange(0, w, max(2, int(unit / 5)))
            y = r * 0.62 * unit + 0.5 * unit * wave(len(x), 14, rng)
            for part in np.array_split(np.c_[x, y], max(1, int(w / (3.2 * unit)))):
                if len(part) > 2:
                    lines([part[:-1]], dark if r % 3 else ink * 0.4 + dark * 0.6,
                          rng.uniform(0.05, 0.11) * unit)
        for _ in range(2):
            c = tuple(int(v) for v in rng.uniform(0.25, 0.75, 2) * (w, h))
            for k in (0.42, 0.22):
                cv2.ellipse(color, c, (int(k * 1.6 * unit), int(k * unit)), 0, 0, 360,
                            [float(v) for v in dark * 0.8], max(1, int(0.08 * unit)))
        color[upper] = light
    elif kind == "ice":
        # Flat facets: each pixel takes the tone of its nearest random point.
        n = max(8, int(w * h / (1.9 * unit) ** 2))
        seeds = rng.random((n, 2)) * (w, h)  # few, large facets
        small = np.stack([xs[::4, ::4], ys[::4, ::4]], -1)[:, :, None] - seeds
        near = np.argmin((small ** 2).sum(-1), axis=2).astype(np.float32)
        near = cv2.resize(near, (w, h), interpolation=cv2.INTER_NEAREST).astype(int)
        tones = np.stack([dark, middle, middle, light, (middle + light) / 2])
        color = tones[rng.integers(0, 5, n)][near].astype(np.float32)
        color[lower] = dark * 0.85 + side * 0.15
        color[upper] = light
    elif kind == "fire":
        color[:] = dark
        color[flames(shrink(base, int(0.24 * unit)), 1.2 * unit, unit, redraw) > 0] = middle
        color[flames(shrink(base, int(0.52 * unit)), 0.6 * unit, unit, redraw) > 0] = light
    elif kind == "water":
        color[lower] = dark
        band = np.sin(ys / unit * 1.7 + 0.8 * np.sin(xs / unit * 1.4 + frame * 2.1) + frame * 2.1)
        color[(band > 0.72) & (face > 0)] = dark * 0.45 + middle * 0.55
        inner = shrink(face, int(0.2 * unit))
        color[(inner > 0) & (shift(inner, 0.2 * unit, 0.2 * unit) == 0) & (band > -0.35)] = light
    elif kind == "bolt":
        color[lower] = dark
        color[shrink(face, int(0.42 * unit)) > 0] = light
    elif kind == "cloud":
        color[(face > 0) & (shift(face, -2 * d, -2 * d) == 0)] = dark
        for _ in range(4):  # little curls
            c = tuple(int(v) for v in rng.uniform(0.25, 0.75, 2) * (w, h))
            cv2.ellipse(color, c, (int(0.45 * unit),) * 2, 0, 160, 350,
                        [float(v) for v in dark * 0.9], max(1, int(0.09 * unit)))

    # Push the letter back in depth, then ink around the block and its front.
    depth = 0 if kind in ("fire", "bolt") else int((0.55 if kind == "cloud" else 0.85) * unit)
    grown = np.eye(depth + 1, dtype=np.uint8)
    body = cv2.dilate(face, grown, anchor=(depth, depth)) if depth else face
    out = np.empty_like(color)
    out[:] = side
    if kind in ("stone", "wood", "ice", "metal"):  # the underside faces away from the light
        under = (shift(face, 0, depth) > 0) & (body > 0)
        out[under] = side * 0.72 + ink * 0.28
    rim = (grow(face, pen) > 0) & (face == 0)
    out[rim] = ink
    out[face > 0] = color[face > 0]
    full = grow(body, int(pen * 1.6))
    out[(full > 0) & (body == 0)] = ink

    size = (w // DETAIL, h // DETAIL)
    out[full == 0] = ink  # keeps the shrunken edge clean
    return (cv2.resize(out, size, interpolation=cv2.INTER_AREA),
            cv2.resize(full, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255,
            cv2.resize(face, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255)


def paste(frame, color, alpha, x, y):
    h, w = frame.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + color.shape[1], w), min(y + color.shape[0], h)
    if x0 >= x1 or y0 >= y1:
        return
    cut = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
    a = alpha[cut][..., None]
    area = frame[y0:y1, x0:x1]
    area[:] = np.clip(area * (1 - a) + color[cut] * a, 0, 255).astype(np.uint8)


def spread(lines, n):
    """n points evenly spaced along several lines, in order."""
    parts = [np.linspace(a, b, 12) for line in lines for a, b in zip(line, line[1:])]
    points = np.vstack(parts)
    return points[np.linspace(0, len(points) - 1, n).astype(int)]


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def tint(frame, tone, amount):
    if amount > 0.01:
        cv2.addWeighted(frame, 1 - amount, np.full_like(frame, tone), amount, 0, frame)


class SolidWord:
    def __init__(self, word, ink, size, now):
        w, h = self.size = size
        points = np.vstack(ink)
        low, high = points.min(axis=0), points.max(axis=0)
        self.rng = rng = np.random.default_rng()
        self.word, self.start = word, now
        self.material = SPELL_MATERIAL.get(word, "stone")
        self.kind, self.shade, self.tone, self.light, _, self.dark = MATERIALS[self.material]
        self.heavy = self.kind in ("metal", "stone", "wood") and word not in ("GUARD", "HOLE")
        # Letter widths in units of height / 7.6, to fit long words on screen.
        step = [(0 if c == "I" else 4) + 2.15 for c in word]
        height = int(np.clip((high - low)[1] * 1.5, 0.40 * h, 0.62 * h))
        self.height = height = int(min(height, 0.94 * w * 7.6 / (sum(step) + 2.0)))
        self.unit = unit = height / 7.6
        self.margin = margin = FLAME_MARGIN if self.kind == "fire" else MARGIN
        total, tall = (sum(step) + 2.0) * unit, (6 + 2 * margin) * unit
        x = np.clip((low + high)[0] / 2 - total / 2, 10, max(10, w - 10 - total))
        y = np.clip((low + high)[1] / 2 - tall / 2, 0, max(0, h - 10 - tall))
        starts = np.r_[0, np.cumsum(step)[:-1]] * unit
        self.places = np.array([(x + s - (margin - 1.9) * unit, y + rng.uniform(-0.25, 0.25) * unit)
                                for s in starts])
        self.floor = h - (6 + margin + 2.1) * unit  # resting height of a fallen letter

        # Share the written ink out between the letters, left to right, and
        # work out where each piece of it has to flow to.
        written = spread([np.asarray(s, float) for s in ink if len(s) > 1], 40 * len(word))
        written = written[np.argsort(written[:, 0], kind="stable")]
        self.flow = []
        for char, piece, place in zip(word, np.array_split(written, len(word)), self.places):
            first = 2 if char == "I" else 0
            lines = [np.array([(int(a) - first, int(b)) for a, b in line.split()], float)
                     for line in GLYPHS[char]]
            goal = place + (spread(lines, len(piece)) + margin) * unit
            self.flow.append((piece[np.argsort(piece[:, 1])], goal[np.argsort(goal[:, 1])]))
        self.ink = [np.asarray(s, np.int32) for s in ink if len(s) > 1]
        self.chips = [rng.uniform(-1, 1, (9, 4)) for _ in word]
        self.bits = rng.random((40, 4))
        self.offset = np.zeros(2)
        self.formed = self.thrown = None

        # Draw the letters in the background so that the camera never freezes.
        self.letters = None
        self.seeds = [int(v) for v in rng.integers(1 << 30, size=len(word))]
        self.worker = threading.Thread(target=self.build, daemon=True)
        self.worker.start()

    def build(self):
        frames = 3 if self.kind in MOVING else 1
        self.letters = [[make_letter(c, self.height, self.material, seed, f)
                         for f in range(frames)] for c, seed in zip(self.word, self.seeds)]

    def throw(self, now):
        """Launch the word at the viewer, once it is solid."""
        if self.formed is not None and self.thrown is None and now > self.formed + 0.3:
            self.thrown = now
            return True
        return False

    def finished(self, now):
        return self.thrown is not None and now > self.thrown + LAUNCH + 0.35

    def fall(self, i, since):
        """Drop of letter i after hanging in the air, with one small bounce."""
        room = max(0.0, self.floor - self.places[i][1])
        t, pull = since - REST - 0.05 * i, 5.0 * self.size[1]
        hit = np.sqrt(2 * room / pull)
        if t <= 0:
            return 0.0, None
        if t < hit:
            return 0.5 * pull * t * t, None
        after = t - hit
        return room - max(0.0, 0.22 * pull * hit * after - 0.5 * pull * after ** 2), after

    def world(self, frame, t):
        """What the word does to its surroundings (t: seconds since it formed)."""
        w, h = self.size
        grow_in = float(ease(t / 0.9))
        center = self.places.mean(axis=0) + self.offset + (self.unit * 5,) * 2
        poly = lambda p, c: cv2.fillPoly(frame, [np.int32(p)], c, cv2.LINE_AA)
        if self.kind == "fire":
            tint(frame, (10, 60, 190), 0.16 * grow_in)
            for a, b, c, d in self.bits:  # embers
                life = (t * (0.35 + 0.5 * b) + c) % 1
                spot = np.array([center[0] + (a - 0.5) * w * 0.8 + 20 * np.sin(9 * life + 6 * d),
                                 center[1] + self.height * 0.6 - life * h * 0.8])
                r = (3 + 7 * d) * (1 - life) * grow_in
                poly(spot + np.array([(0, -1.6), (0.8, 0), (0, 1.2), (-0.8, 0)]) * r,
                     self.tone if a > 0.4 else self.light)
        elif self.kind == "ice":
            tint(frame, (250, 215, 170), 0.18 * grow_in)
            for k, (a, b, c, d) in enumerate(self.bits):  # shards grow in from the edges
                long, wide = (0.10 + 0.20 * b) * h * grow_in, (0.03 + 0.05 * c) * h
                along, lean = a * (w if k % 2 else h), (d - 0.5) * h * 0.12
                tip = [(along - wide, 0), (along + lean, long), (along + wide, 0)]
                if k % 2 == 0:
                    tip = [(q, p) for p, q in tip]
                if k % 4 > 1:
                    tip = [(p, h - q) if k % 2 else (w - p, q) for p, q in tip]
                poly(tip, (self.light, self.tone, self.shade)[k % 3])
                cv2.line(frame, *[tuple(int(v) for v in q) for q in tip[:2]], self.dark, 1, cv2.LINE_AA)
        elif self.kind == "water" and self.word != "OIL":
            xs = np.arange(0, w + 24, 24)
            for lift, tone, speed in ((0.27, self.shade, 2.2), (0.22, self.tone, -3.1)):
                top = h - lift * h * grow_in + 13 * np.sin(xs / 95 + speed * t) * grow_in
                over = frame.copy()
                cv2.fillPoly(over, [np.int32(np.r_[np.c_[xs, top], [(w + 24, h), (0, h)]])], tone)
                cv2.addWeighted(over, 0.72, frame, 0.28, 0, frame)
                cv2.polylines(frame, [np.int32(np.c_[xs, top])], False, self.light, 4, cv2.LINE_AA)
        elif self.word == "OIL":
            for a, b, c, d in self.bits[:16]:  # long drips
                x, top = center[0] + (a - 0.5) * self.height * 2, center[1] + self.height * 0.3
                end = top + (h - top) * ease(t * (0.3 + 0.7 * b) - 0.3 * c)
                cv2.line(frame, (int(x), int(top)), (int(x), int(end)), self.tone, int(5 + 9 * d))
                cv2.circle(frame, (int(x), int(end)), int(5 + 8 * d), self.tone, -1, cv2.LINE_AA)
        elif self.word == "LIGHT":
            tint(frame, (235, 255, 255), 0.30 * grow_in)
            for k in range(14):
                a = k * np.pi / 7 + 0.25 * t
                b = a + 0.10 + 0.05 * (k % 3)
                reach = w * grow_in
                over = [center, center + reach * np.array([np.cos(a), np.sin(a)]),
                        center + reach * np.array([np.cos(b), np.sin(b)])]
                poly(over, self.light)
        elif self.kind == "bolt":
            tint(frame, (70, 30, 30), 0.35 * grow_in)
            turn, beat = divmod(t, 0.75)
            if beat < 0.20:  # a new strike every beat
                if beat < 0.06:
                    tint(frame, (255, 255, 255), 0.55)
                draw = np.random.default_rng([self.seeds[0], int(turn)])
                x = np.linspace(draw.uniform(0, w), draw.uniform(0.1, 0.9) * w, 9)
                p = np.c_[x + draw.normal(0, 45, 9), np.linspace(-10, h, 9)]
                for tone, thick in ((self.dark, 20), (self.tone, 13), (self.light, 5)):
                    cv2.polylines(frame, [np.int32(p)], False, tone, thick, cv2.LINE_AA)
        elif self.kind == "cloud":
            for a, b, c, d in self.bits[:24 if self.word == "STORM" else 9]:  # wind
                x = ((a + t * (0.9 + 1.2 * b)) % 1.5 - 0.25) * w
                xs = np.linspace(0, (0.10 + 0.2 * d) * w, 12)
                p = np.c_[x + xs, c * h + 12 * np.sin(xs / 60 + 5 * t)]
                cv2.polylines(frame, [np.int32(p)], False, self.light, int(2 + 3 * d), cv2.LINE_AA)
        elif self.word == "HOLE":
            size = np.array([0.36 * w, 0.13 * h]) * grow_in
            spot = (int(w / 2), int(h * 0.86))
            for k, tone in ((1.08, self.dark), (1.0, (0, 0, 0))):
                cv2.ellipse(frame, spot, tuple(int(v * k) for v in size), 0, 0, 360, tone, -1, cv2.LINE_AA)

    def draw(self, frame, now, hand=None):
        t = now - self.start
        w, h = self.size
        if self.formed is None:
            # Glow until the letters are ready, then let the ink flow into them.
            if t < FLARE or self.letters is None:
                pulse = 6 + 4 * np.sin(t * 22)
                cv2.polylines(frame, self.ink, False, self.tone, int(10 + pulse), cv2.LINE_AA)
                cv2.polylines(frame, self.ink, False, (255, 255, 255), 5, cv2.LINE_AA)
                return frame
            self.formed = now
        since = now - self.formed
        solid = FLOW + STAGGER * (len(self.word) - 1) + POP
        gone = 0.0 if self.thrown is None else (now - self.thrown) / LAUNCH
        if since > solid and gone < 1:
            self.world(frame, since - solid)
        if self.word == "GUARD" and hand is not None and since > solid and not gone:
            middle = self.places.mean(axis=0) + self.unit * 5  # a shield follows your hand
            self.offset += 0.35 * (hand - middle - self.offset)

        shake, centre = 0.0, np.array([w / 2, h / 2])
        for i, (drawings, place) in enumerate(zip(self.letters, self.places)):
            mine = since - i * STAGGER
            if mine < FLOW:
                begin, goal = self.flow[i]
                k = float(ease(max(0, mine) / FLOW))
                swirl = np.sin(np.pi * k) * self.unit * 1.2
                turn = np.linspace(0, 7, len(begin))
                p = begin * (1 - k) + goal * k + swirl * np.c_[np.cos(turn + 5 * k), np.sin(turn + 5 * k)]
                r = 4 + k * 0.75 * self.unit
                for grow_by, tone in ((4, self.dark), (0, self.tone if k > 0.5 else (255, 255, 255))):
                    for q in p:
                        cv2.circle(frame, (int(q[0]), int(q[1])), int(r + grow_by), tone, -1, cv2.LINE_AA)
                continue
            age = mine - FLOW
            speed = REDRAW if self.kind in MOVING else REDRAW / 2
            color, alpha, face = drawings[int(t * speed + i) % len(drawings)]
            high, wide = alpha.shape
            x, y = place + self.offset
            landed, falling = None, 0.0
            if self.heavy:
                drop, landed = self.fall(i, since - solid)
                y += drop
                if landed is None and drop > 0:
                    falling = min(1.0, drop / (0.3 * h))
            else:
                y += 0.03 * self.height * np.sin(2.2 * t + 0.6 * i) * min(1, age)
            middle = np.array([x + wide / 2, y + high / 2])
            scale = 1.0
            if age < POP:  # it snaps solid with a small overshoot
                scale = 1 + 0.12 * np.sin(np.pi * age / POP)
                shake = max(shake, 0.35 * (1 - age / POP))
            if gone > 0:
                if gone >= 1:
                    continue
                scale = 1 + 5 * gone ** 2.2
                middle = middle + (middle - centre) * 1.6 * gone ** 2.2
            if landed is not None and landed < 0.3:
                shake = max(shake, 1.3 * (1 - landed / 0.3))
            if self.kind in ("metal", "ice") and scale == 1:  # hard bars of light pass by
                across = np.arange(wide)[None] + np.arange(high)[:, None] * 0.6 + x - self.places[0][0]
                far = across - ((t * 900) % 3600 - 200)
                bars = ((np.abs(far) < 13) | (np.abs(far - 30) < 5)) & (face > 0.5)
                if bars.any():
                    color = np.where(bars[..., None], np.float32(self.light), color)
            # Springy squash: hard at first, then a wobble that dies away.
            hit = landed if landed is not None else age
            spring = np.exp(-6.5 * hit) * np.cos(21 * hit) * (0.09 if landed is not None else 0.08)
            tall_by = 1 - spring + 0.05 * falling
            sway = 0.0 if landed is not None else 0.012 * np.sin(1.9 * t + 1.7 * i)
            angle = sway + 0.2 * spring * (1 if i % 2 else -1)
            if gone > 0:
                angle += 0.5 * gone * (1 if i % 2 else -1)
            foot = high - (self.margin - 1.0) * self.unit
            color, alpha = pose(color, alpha, foot, angle, 1 / np.sqrt(tall_by), tall_by)
            if scale != 1:
                shape = (int(wide * scale), int(high * scale))
                color, alpha = cv2.resize(color, shape), cv2.resize(alpha, shape)
            paste(frame, color, alpha, int(middle[0] - alpha.shape[1] / 2),
                  int(middle[1] - alpha.shape[0] / 2))
            burst = landed if self.heavy else age
            if burst is not None and burst < 0.45:
                self.scatter(frame, i, middle, burst)

        if 0 < gone < 1:  # speed lines rush outwards
            for a, b, c, d in self.bits:
                ray = np.array([np.cos(a * 6.28), np.sin(a * 6.28)]) * w
                r = 0.25 + 0.3 * b + 0.5 * gone
                cv2.line(frame, tuple(int(v) for v in centre + ray * r),
                         tuple(int(v) for v in centre + ray * (r + 0.12 + 0.2 * c)),
                         (255, 255, 255), int(2 + 4 * d), cv2.LINE_AA)
            shake = max(shake, gone)
        elif gone >= 1:  # it hits: a flash in its own colour
            tint(frame, self.light, max(0.0, 0.95 - (gone - 1) * LAUNCH / 0.35))
        if shake > 0:
            d = 7 * shake * np.array([np.sin(t * 95), np.cos(t * 80)])
            frame = cv2.warpAffine(frame, np.float32([[1, 0, d[0]], [0, 1, d[1]]]),
                                   frame.shape[1::-1], borderMode=cv2.BORDER_REFLECT)
        return frame

    def scatter(self, frame, i, middle, since):
        """Flat chips of the material fly off."""
        for dx, dy, spin, size in self.chips[i]:
            c = middle + self.height * np.array(
                [dx * (0.35 + 1.5 * since), 0.4 + dy * 0.2 - since + 3.4 * since ** 2])
            r = self.height * 0.04 * (1.3 + size) * (1 - since / 0.45)
            a = spin * 3 + since * 9 * spin + np.array([0, 1.9, 4.1])
            chip = np.int32(c + r * np.c_[np.cos(a), np.sin(a)])
            cv2.fillPoly(frame, [chip], self.tone, cv2.LINE_AA)
            cv2.polylines(frame, [chip], True, self.dark, 1, cv2.LINE_AA)
