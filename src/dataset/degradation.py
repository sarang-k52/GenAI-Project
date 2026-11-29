"""Synthetic old-photograph degradation pipeline (numpy + OpenCV only, fully seedable).

Every function takes/returns an HxWx3 uint8 RGB array and an np.random.Generator `rng`, so
validation / test damage is reproducible by passing a fixed seed.
"""
import cv2
import numpy as np

DEFAULT_PROBS = dict(blur=0.5, fade=0.6, sepia=0.25, scratches=0.5, dust=0.5,
                     missing=0.4, noise=0.6, jpeg=0.5)
# physical order: the photo ages first, is damaged, then gets scanned (noise + JPEG)
ORDER = ["blur", "fade", "sepia", "scratches", "dust", "missing", "noise", "jpeg"]


def _scale(img):
    return max(img.shape[:2]) / 128.0


def add_blur(img, rng):
    return cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.8, 2.5)) * _scale(img) ** 0.5)


def add_fade(img, rng):
    contrast = rng.uniform(0.45, 0.85)
    shift = rng.uniform(10, 55)
    out = img.astype(np.float32) * contrast + (1 - contrast) * 128 + shift
    return np.clip(out, 0, 255).astype(np.uint8)


def add_sepia(img, rng):
    m = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]], dtype=np.float32)
    sep = np.clip(img.astype(np.float32) @ m.T, 0, 255)
    a = rng.uniform(0.5, 1.0)
    return np.clip(a * sep + (1 - a) * img, 0, 255).astype(np.uint8)


def add_noise(img, rng):
    sigma = rng.uniform(5, 30)
    if rng.random() < 0.5:   # film grain: same noise on all channels
        n = rng.normal(0, sigma, img.shape[:2])[..., None].repeat(3, axis=2)
    else:
        n = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def add_scratches(img, rng):
    h, w = img.shape[:2]
    overlay = img.copy()
    mask = np.zeros((h, w), np.uint8)
    for _ in range(int(rng.integers(1, 7))):
        length = rng.uniform(0.2, 1.0) * max(h, w)
        ang = np.deg2rad(rng.normal(90, 20) if rng.random() < 0.6 else rng.uniform(0, 180))
        p = np.array([rng.uniform(0, w), rng.uniform(0, h)])
        pts = [p.copy()]
        for _ in range(3):   # slightly wobbly polyline
            p = p + np.array([np.cos(ang), np.sin(ang)]) * length / 3 + rng.normal(0, 1.5, 2)
            pts.append(p.copy())
        pts = np.round(np.array(pts)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask, [pts], False, 255, int(rng.integers(1, 3)))
    color = int(rng.integers(200, 256)) if rng.random() < 0.7 else int(rng.integers(0, 50))
    alpha = rng.uniform(0.6, 1.0)
    overlay[mask > 0] = color
    return np.clip(alpha * overlay + (1 - alpha) * img, 0, 255).astype(np.uint8)


def add_dust(img, rng):
    h, w = img.shape[:2]
    out = img.copy()
    s = _scale(img)
    for _ in range(int(rng.integers(10, 61))):
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        col = int(rng.integers(215, 256)) if rng.random() < 0.7 else int(rng.integers(0, 40))
        cv2.ellipse(out, c, (max(1, int(rng.integers(1, 3) * s)), max(1, int(rng.integers(1, 3) * s))),
                    float(rng.uniform(0, 180)), 0, 360, (col, col, col), -1)
    return out


def add_missing_regions(img, rng):
    h, w = img.shape[:2]
    out = img.copy()
    for _ in range(int(rng.integers(1, 4))):
        col = [(245, 245, 240), (235, 225, 200), (20, 20, 20), (140, 140, 140)][int(rng.integers(0, 4))]
        if rng.random() < 0.6:   # irregular blob
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            r = rng.uniform(0.06, 0.16) * min(h, w)
            n = int(rng.integers(8, 15))
            angs = np.sort(rng.uniform(0, 2 * np.pi, n))
            rad = r * rng.uniform(0.5, 1.2, n)
            pts = np.stack([cx + rad * np.cos(angs), cy + rad * np.sin(angs)], 1).astype(np.int32)
            cv2.fillPoly(out, [pts.reshape(-1, 1, 2)], col)
        else:                    # thick brush stroke (tear / fold)
            p = np.array([rng.uniform(0, w), rng.uniform(0, h)])
            pts = [p.copy()]
            for _ in range(int(rng.integers(3, 6))):
                p = p + rng.normal(0, 0.12 * min(h, w), 2)
                pts.append(p.copy())
            pts = np.round(np.array(pts)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], False, col, int(rng.integers(3, 9) * _scale(img)))
    return out


def add_jpeg(img, rng):
    q = int(rng.integers(10, 41))
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


FUNCS = dict(blur=add_blur, fade=add_fade, sepia=add_sepia, scratches=add_scratches, dust=add_dust,
             missing=add_missing_regions, noise=add_noise, jpeg=add_jpeg)


def degrade_image(img, rng=None, probs=None, return_ops=False):
    """Apply a random combination of degradations (at least one). Pass a seeded `rng` to reproduce."""
    rng = rng if rng is not None else np.random.default_rng()
    probs = {**DEFAULT_PROBS, **(probs or {})}
    chosen = [k for k in ORDER if rng.random() < probs[k]]
    if not chosen:
        chosen = [ORDER[int(rng.integers(0, len(ORDER)))]]
    out = np.ascontiguousarray(img)
    for k in ORDER:
        if k in chosen:
            out = FUNCS[k](out, rng)
    return (out, chosen) if return_ops else out
