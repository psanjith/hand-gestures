"""Turn air-written strokes into a word, using macOS's offline text recognition."""
import cv2
import numpy as np
import Quartz
import Vision
from Foundation import NSData

SPELLS = ["STEEL", "IRON", "STONE", "FIRE", "WATER", "ICE", "THUNDER", "STORM",
          "AIR", "GUARD", "WOOD", "LIGHT", "HOLE", "OIL", "BULLET", "SWORD"]


def render_ink(strokes, height=200, pad=60, ink=14):
    """Draw strokes (lists of (x, y) pixels) as dark ink on a tight white page."""
    strokes = [np.asarray(s, dtype=float) for s in strokes if len(s) > 1]
    if not strokes:
        return None
    pts = np.vstack(strokes)
    low, size = pts.min(axis=0), np.ptp(pts, axis=0)
    if size.max() < 20:
        return None
    # Limit by width too, so a flat scribble does not become a huge image.
    scale = min(height / max(size[1], 1), 1600 / max(size[0], 1))
    w, h = (size * scale).astype(int) + 2 * pad
    page = np.full((h, w, 3), 255, np.uint8)
    for s in strokes:
        p = ((s - low) * scale + pad).astype(np.int32)
        cv2.polylines(page, [p], False, (0, 0, 0), ink, cv2.LINE_AA)
    return page


def read_candidates(page):
    """Return possible readings of the page, best first, as A-Z strings."""
    # Hand over raw pixels. Encoding to PNG crashed Apple's decoder in the app.
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    raw = gray.tobytes()
    provider = Quartz.CGDataProviderCreateWithCFData(
        NSData.dataWithBytes_length_(raw, len(raw)))
    image = Quartz.CGImageCreate(
        w, h, 8, 8, w, Quartz.CGColorSpaceCreateDeviceGray(),
        Quartz.kCGImageAlphaNone, provider, None, False,
        Quartz.kCGRenderingIntentDefault)

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setRecognitionLanguages_(["en-US"])
    request.setUsesLanguageCorrection_(True)
    request.setCustomWords_(SPELLS)
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(image, None)
    ok, error = handler.performRequests_error_([request], None)
    if not ok:
        raise RuntimeError(f"Text recognition failed: {error}")

    # Widely spaced letters can come back as several pieces: join left to right.
    pieces = sorted(request.results() or [],
                    key=lambda r: r.boundingBox().origin.x)
    options = [[c.string() for c in p.topCandidates_(5)] for p in pieces]
    words = []
    for i in range(max(map(len, options), default=0)):
        text = "".join(o[min(i, len(o) - 1)] for o in options if o)
        text = text.upper().translate(str.maketrans("015", "OIS"))
        word = "".join(c for c in text if "A" <= c <= "Z")
        if word and word not in words:
            words.append(word)
    return words


def one_letter_off(a, b):
    """True if one added, missing or wrong letter separates a and b."""
    if abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return a[i + 1:] == b[i + 1:] or a[i:] == b[i + 1:] or a[i + 1:] == b[i:]


def match_spell(candidates):
    """Return (word, is_known_spell); unknown words keep their best reading."""
    if not candidates:
        return None, False
    best = candidates[0]
    if best in SPELLS:
        return best, True
    # Short words have too many neighbours to correct safely.
    close = [s for s in SPELLS if len(best) >= 4 and one_letter_off(best, s)]
    return (close[0], True) if len(close) == 1 else (best, False)


def read_word(strokes):
    """Read the ink, redrawing it at other sizes if no known spell is found."""
    seen = []
    for height, pad, ink in [(200, 60, 14), (100, 100, 8), (60, 60, 6), (200, 200, 24)]:
        page = render_ink(strokes, height, pad, ink)
        if page is None:
            break
        found = read_candidates(page)
        if found and found[0] in SPELLS:
            print(f"Read: {found[0]}", flush=True)
            return found[0], True
        seen += [f for f in found if f not in seen]
    word, known = match_spell(seen)
    print(f"Readings: {seen[:6]} -> {word}", flush=True)
    return word, known
