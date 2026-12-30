"""Turns written ink into a solid, hand-drawn looking word that can be thrown.

Everything is flat colour with hard-edged shadows and ink outlines. Each kind of
material changes the outline of the letters as well as their colour.
"""
import threading
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Luckiest Guy by Astigmatic, Apache License 2.0 (see fonts/).
FONT_FILE = str(Path(__file__).parent / "fonts" / "LuckiestGuy.ttf")
CAPITAL = 7.4   # height of a capital letter, in units
SPACING = 0.45  # gap between letters, in units

APPEAR = 0.15   # how long the word takes to form
LAUNCH = 0.50   # how long a thrown word takes to leave
FLAME_FRAMES, FLAME_STEPS = 14, 3  # drawings in one loop of fire, and time between them
FLAME_RATE = 14  # fire drawings per second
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
    "light": ("light", (150, 214, 246), (206, 244, 255), (246, 254, 255), (96, 176, 226), (50, 116, 170)),
    "cloud": ("cloud", (206, 184, 168), (240, 230, 222), (255, 255, 255), (170, 142, 124), (104, 80, 66)),
}
SPELL_MATERIAL = {
    "STEEL": "steel", "SWORD": "steel", "GUARD": "steel", "IRON": "iron",
    "BULLET": "brass", "WOOD": "wood", "ICE": "ice", "FIRE": "fire", "WATER": "water",
    "OIL": "oil", "THUNDER": "bolt", "LIGHT": "light", "STORM": "cloud", "AIR": "cloud"}
MOVING = {"water", "bolt"}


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


@lru_cache(maxsize=16)
def font_for(unit):
    """The font at the size where capitals are CAPITAL units tall."""
    box = ImageFont.truetype(FONT_FILE, 1000).getbbox("H")
    return ImageFont.truetype(FONT_FILE, max(1, round(1000 * CAPITAL * unit / (box[3] - box[1]))))


def letter_width(char):
    """Width of a letter in units."""
    box = font_for(100).getbbox(char)
    return (box[2] - box[0]) / 100


def outline(char, unit, kind, tilt, rng):
    """The front of one letter, as a mask."""
    font = font_for(unit)
    box, top = font.getbbox(char), font.getbbox("H")[1]
    pad = int((FLAME_MARGIN if kind == "fire" else MARGIN) * unit)
    page = Image.new("L", (box[2] - box[0] + 2 * pad, int(CAPITAL * unit) + 2 * pad))
    ImageDraw.Draw(page).text((pad - box[0], pad - top), char, 255, font)
    mask = np.uint8(np.array(page.rotate(np.degrees(tilt), Image.BICUBIC)) > 127) * 255
    if kind == "cloud":  # puffs all along the edge
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            for x, y in c[::max(1, int(0.75 * unit)), 0]:
                cv2.circle(mask, (int(x), int(y)), int(unit * rng.uniform(0.35, 0.60)), 255, -1)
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


def cloudy(shape, across, up, rng):
    """Smooth random blotches from about 0 to 1, across x up pixels in size."""
    total = 0
    for part in (1, 0.5):
        small = rng.random((int(shape[0] / (up * part)) + 3, int(shape[1] / (across * part)) + 3))
        total = total + part * cv2.resize(small.astype(np.float32), shape[::-1],
                                          interpolation=cv2.INTER_CUBIC)
    return total / 1.5


def make_fire(char, height, seed):
    """Paint a burning letter by letting heat rise from it. Returns a loop."""
    rng = np.random.default_rng(seed)
    unit = height / 7.6
    big = outline(char, unit * DETAIL, "fire", np.radians(rng.uniform(-2.5, 2.5)), rng)
    size = (big.shape[1] // DETAIL, big.shape[0] // DETAIL)
    face = cv2.resize(big, size, interpolation=cv2.INTER_AREA)
    fuel = cv2.resize(face, None, fx=0.5, fy=0.5,
                      interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    h, w = fuel.shape
    k = unit / 40  # everything below was tuned with 40-pixel units
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    span = FLAME_FRAMES * FLAME_STEPS
    warm_up = 80
    steps = warm_up + 2 * span
    roll = int(np.ceil(4 * k * steps)) + 1
    sway = cloudy((h + roll, w), max(4, 26 * k), max(4, 40 * k), rng) - 0.5
    chill = cloudy((h + roll, w), max(4, 13 * k), max(4, 30 * k), rng)
    heat, kept = np.zeros_like(fuel), []
    for t in range(steps):
        a, b = int(3 * k * t), int(4 * k * t)
        c = chill[b:b + h]
        heat = cv2.remap(heat, xs + 7 * k * sway[a:a + h], ys + 3.2 * k, cv2.INTER_LINEAR)
        heat = np.clip(heat - 0.068 * (0.32 + 1.6 * c ** 2), 0, 1)
        heat = cv2.GaussianBlur(np.maximum(heat, fuel * (0.8 + 0.2 * c)), (0, 0), 0.7)
        if t >= warm_up and (t - warm_up) % FLAME_STEPS == 0:
            kept.append(heat)

    deep = np.clip(cv2.distanceTransform(np.uint8(face > 127), cv2.DIST_L2, 5) / (0.75 * unit), 0, 1)
    top = np.clip(np.arange(size[1]) / unit, 0, 1)[:, None]  # never cut off flat
    stops = [0, 0.22, 0.45, 0.68, 1]
    paint = [(10, 10, 90), (20, 40, 205), (20, 120, 250), (60, 200, 255), (215, 250, 255)]
    drawings = []
    for i in range(FLAME_FRAMES):
        # Fade the end of the loop into what came before its start.
        mix = i / FLAME_FRAMES
        now = cv2.resize(kept[i + FLAME_FRAMES] * (1 - mix) + kept[i] * mix, size,
                         interpolation=cv2.INTER_CUBIC)
        glow = np.clip(0.62 * now + 0.38 * deep, 0, 1)
        color = np.stack([np.interp(glow, stops, [c[n] for c in paint]) for n in range(3)], -1)
        alpha = np.clip((now - 0.10) / 0.16, 0, 1) * top
        drawings.append((color.astype(np.float32), alpha.astype(np.float32),
                         face.astype(np.float32) / 255))
    return drawings


def make_letter(char, height, material, seed, frame=0):
    """Return colour, alpha and front face of one drawing of a letter."""
    kind, *colors = MATERIALS[material]
    dark, middle, light, side, ink = [np.array(c, np.float32) for c in colors]
    rng = np.random.default_rng(seed)
    unit = height * DETAIL / 7.6
    tilt = np.radians(rng.uniform(-2.5, 2.5))
    face = reshape(outline(char, unit, kind, tilt, rng), kind, unit, rng, frame)
    h, w = face.shape
    pen = max(1, int(0.10 * unit))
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
        color[np.abs(ys - horizon + 0.16 * unit) < 0.07 * unit] = middle * 0.55 + light * 0.45
        color[(ys > horizon + 1.9 * unit)] = middle
        color[lower], color[upper] = side * 0.4 + dark * 0.6, middle * 0.5 + light * 0.5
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
    elif kind == "water":
        color[lower] = dark
        band = np.sin(ys / unit * 1.7 + 0.8 * np.sin(xs / unit * 1.4 + frame * 2.1) + frame * 2.1)
        color[(band > 0.72) & (face > 0)] = dark * 0.45 + middle * 0.55
        inner = shrink(face, int(0.2 * unit))
        color[(inner > 0) & (shift(inner, 0.2 * unit, 0.2 * unit) == 0) & (band > -0.35)] = light
    elif kind == "bolt":
        color[lower] = dark
        color[shrink(face, int(0.42 * unit)) > 0] = light
    elif kind == "light":  # clean and bright, with only a soft edge
        color[:] = light
        color[lower] = middle
    elif kind == "cloud":
        color[(face > 0) & (shift(face, -2 * d, -2 * d) == 0)] = dark
        for _ in range(4):  # little curls
            c = tuple(int(v) for v in rng.uniform(0.25, 0.75, 2) * (w, h))
            cv2.ellipse(color, c, (int(0.45 * unit),) * 2, 0, 160, 350,
                        [float(v) for v in dark * 0.9], max(1, int(0.09 * unit)))

    # Push the letter back in depth, then ink around the block and its front.
    depth = 0 if kind == "bolt" else int((0.55 if kind == "cloud" else 0.85) * unit)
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


def make_drawings(char, height, material, seed):
    """All the drawings of one letter: one if it is still, more if it moves."""
    kind = MATERIALS[material][0]
    if kind == "fire":
        return make_fire(char, height, seed)
    return [make_letter(char, height, material, seed, f) for f in range(3 if kind in MOVING else 1)]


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


class SolidWord:
    def __init__(self, word, ink, size, now):
        w, h = self.size = size
        points = np.vstack(ink)
        low, high = points.min(axis=0), points.max(axis=0)
        rng = np.random.default_rng()
        self.word, self.start = word, now
        self.material = SPELL_MATERIAL.get(word, "stone")
        self.kind = MATERIALS[self.material][0]
        # Letter widths in units of height / 7.6, to fit long words on screen.
        step = [letter_width(c) + SPACING for c in word]
        height = int(np.clip((high - low)[1] * 1.5, 0.40 * h, 0.62 * h))
        self.height = height = int(min(height, 0.94 * w * 7.6 / (sum(step) + 1.6)))
        unit = height / 7.6
        margin = FLAME_MARGIN if self.kind == "fire" else MARGIN
        total, tall = (sum(step) + 1.6) * unit, (CAPITAL + 2 * margin) * unit
        # The word appears where it was written.
        room = 10 + (1.0 * unit if self.kind == "fire" else 0)  # flames spread sideways
        x = np.clip((low + high)[0] / 2 - total / 2, room, max(room, w - room - total))
        edge = (margin - 0.4) * unit  # empty border that may leave the screen
        y = np.clip((low + high)[1] / 2 - tall / 2, -edge, max(-edge, h - tall + edge))
        starts = np.r_[0, np.cumsum(step)[:-1]] * unit
        self.places = np.array([(x + s - edge, y + rng.uniform(-0.25, 0.25) * unit)
                                for s in starts])
        self.ink = [np.asarray(s, np.int32) for s in ink if len(s) > 1]
        self.formed = self.thrown = None

        # Draw the letters in the background so that the camera never freezes.
        self.letters = None
        self.seeds = [int(v) for v in rng.integers(1 << 30, size=len(word))]
        self.worker = threading.Thread(target=self.build, daemon=True)
        self.worker.start()

    def build(self):
        self.letters = [make_drawings(c, self.height, self.material, seed)
                        for c, seed in zip(self.word, self.seeds)]

    def throw(self, now):
        """Launch the word at the viewer, once it is solid."""
        if self.formed is not None and self.thrown is None and now > self.formed + 0.3:
            self.thrown = now
            return True
        return False

    def finished(self, now):
        return self.thrown is not None and now > self.thrown + LAUNCH

    def draw(self, frame, now):
        if self.formed is None:
            if self.letters is None:  # keep the writing up until the word is ready
                cv2.polylines(frame, self.ink, False, (255, 245, 220), 8, cv2.LINE_AA)
                return frame
            self.formed = now
        grown = min(1.0, 0.75 + 0.25 * (now - self.formed) / APPEAR)
        gone = 0.0 if self.thrown is None else (now - self.thrown) / LAUNCH
        if gone >= 1:
            return frame
        scale = grown + 5 * gone ** 2.2
        centre = np.array(self.size) / 2
        rate = FLAME_RATE if self.kind == "fire" else REDRAW
        for i, (drawings, place) in enumerate(zip(self.letters, self.places)):
            color, alpha, _ = drawings[int((now - self.start) * rate + i) % len(drawings)]
            high, wide = alpha.shape
            middle = place + np.array([wide, high]) / 2
            middle = middle + (middle - centre) * 1.6 * gone ** 2.2
            if scale != 1:
                shape = (int(wide * scale), int(high * scale))
                color, alpha = cv2.resize(color, shape), cv2.resize(alpha, shape)
            paste(frame, color, alpha, int(middle[0] - alpha.shape[1] / 2),
                  int(middle[1] - alpha.shape[0] / 2))
        return frame
