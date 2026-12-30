"""Turns written ink into a solid, hand-drawn looking word that can be thrown.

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

APPEAR = 0.15   # how long the word takes to form
LAUNCH = 0.50   # how long a thrown word takes to leave
FLAME_FRAMES = 6  # drawings in one loop of the fire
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


def flame_roots(mask, unit, rng):
    """Choose where flames grow from: spots along the top edge of the letter."""
    columns = np.flatnonzero(mask.any(axis=0))
    roots, x = [], columns[0] + 0.45 * unit
    big = rng.random() < 0.5
    while x < columns[-1] - 0.3 * unit:
        y = np.argmax(mask[:, int(x)] > 0)
        # Alternate big and small flames so that they never form an even row.
        tall = rng.uniform(1.7, 2.5) if big else rng.uniform(0.7, 1.2)
        wide = rng.uniform(0.62, 0.80) if big else rng.uniform(0.42, 0.58)
        roots.append((x, y, wide * unit, tall * unit, rng.uniform(0, 2 * np.pi)))
        x += (0.95 if big else 0.75) * unit * rng.uniform(0.9, 1.15)
        big = not big
    return roots


def flames(mask, roots, size, unit, frame):
    """The letter with its flames, scaled by size, at one moment of the loop."""
    out = mask.copy()
    turn = 2 * np.pi * frame / FLAME_FRAMES
    s = np.linspace(0, 1, 24)
    for x, y, wide, tall, phase in roots:
        high = tall * size * (1 + 0.16 * np.sin(turn + phase))
        # A curl that travels upwards, stronger towards the tip.
        middle = x + 0.34 * unit * s ** 1.2 * np.sin(3.4 * s - turn + phase)
        half = wide * (0.35 + 0.65 * size) * (1 - s) ** 0.75 * (1 + 0.35 * np.sin(np.pi * s))
        up = y + 0.55 * unit - s * (high + 0.55 * unit)
        shape = np.r_[np.c_[middle - half, up], np.c_[middle + half, up][::-1]]
        cv2.fillPoly(out, [np.int32(shape)], 255)
    # Rounds off the notches where flames meet the letter.
    return np.uint8(cv2.GaussianBlur(out, (0, 0), 0.07 * unit) > 127) * 255


def make_letter(char, height, material, seed, frame=0):
    """Return colour, alpha and front face of one drawing of a letter."""
    kind, *colors = MATERIALS[material]
    dark, middle, light, side, ink = [np.array(c, np.float32) for c in colors]
    rng = np.random.default_rng(seed)
    unit = height * DETAIL / 7.6
    tilt = np.radians(rng.uniform(-4, 4))
    face = reshape(outline(char, unit, kind, tilt, rng), kind, unit, rng, frame)
    face = bend(face, unit, rng, frame, 0.05 if kind in MOVING else 0.0)
    base = face
    if kind == "fire":
        roots = flame_roots(base, unit, rng)
        face = flames(base, roots, 1.0, unit, frame)
    h, w = face.shape
    pen = max(1, int((0.03 if kind == "fire" else 0.10) * unit))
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
    elif kind == "fire":
        # Hotter layers sit lower and deeper: red, orange, amber, pale yellow.
        color[:] = dark
        amber = middle * 0.45 + light * 0.55
        for inset, size, tone in ((0.12, 0.74, middle), (0.27, 0.46, amber), (0.42, 0.20, light)):
            core = shrink(base, int(inset * unit))
            color[flames(core, roots, size, unit, frame) > 0] = tone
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
        step = [(0 if c == "I" else 4) + 2.15 for c in word]
        height = int(np.clip((high - low)[1] * 1.5, 0.40 * h, 0.62 * h))
        self.height = height = int(min(height, 0.94 * w * 7.6 / (sum(step) + 2.0)))
        unit = height / 7.6
        margin = FLAME_MARGIN if self.kind == "fire" else MARGIN
        total, tall = (sum(step) + 2.0) * unit, (6 + 2 * margin) * unit
        # The word appears where it was written.
        x = np.clip((low + high)[0] / 2 - total / 2, 10, max(10, w - 10 - total))
        edge = (margin - 1.9) * unit  # empty border that may leave the screen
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
        frames = {"fire": FLAME_FRAMES}.get(self.kind, 3 if self.kind in MOVING else 1)
        self.letters = [[make_letter(c, self.height, self.material, seed, f)
                         for f in range(frames)] for c, seed in zip(self.word, self.seeds)]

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
        for i, (drawings, place) in enumerate(zip(self.letters, self.places)):
            color, alpha, _ = drawings[int((now - self.start) * REDRAW + i) % len(drawings)]
            high, wide = alpha.shape
            middle = place + np.array([wide, high]) / 2
            middle = middle + (middle - centre) * 1.6 * gone ** 2.2
            if scale != 1:
                shape = (int(wide * scale), int(high * scale))
                color, alpha = cv2.resize(color, shape), cv2.resize(alpha, shape)
            paste(frame, color, alpha, int(middle[0] - alpha.shape[1] / 2),
                  int(middle[1] - alpha.shape[0] / 2))
        return frame
