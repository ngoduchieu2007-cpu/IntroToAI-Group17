"""Hand-crafted features: an HSV color histogram (128 numbers), HOG edge directions (1764) and LBP texture
codes (236), 2128 numbers per photo.
"""

import numpy as np
from PIL import Image

from vnfood.data import load_image

IMAGE_SIZE = 128
HSV_BINS = (8, 4, 4)
HOG_CELL = 16
HOG_BINS = 9
LBP_GRID = 2
FEATURE_DIMENSIONS = {
    "HSV": int(np.prod(HSV_BINS)),
    "HOG": (IMAGE_SIZE // HOG_CELL - 1) ** 2 * 4 * HOG_BINS,
    "LBP": LBP_GRID ** 2 * 59,
}
ALL_FEATURES = tuple(FEATURE_DIMENSIONS)


def select_features(matrix, groups):
    """Select named groups in the order used by the feature extractor."""
    if tuple(groups) == ALL_FEATURES:
        return matrix
    start = 0
    columns = []
    for name, width in FEATURE_DIMENSIONS.items():
        if name in groups:
            columns.append(matrix[..., start : start + width])
        start += width
    return np.concatenate(columns, axis=-1)


def _square(img, size):
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return img.crop((left, top, left + side, top + side)).resize((size, size), Image.BILINEAR)


def hsv_histogram(img):
    """Color: the share of pixels in each hue / saturation / brightness bin."""
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 256.0
    hist, _ = np.histogramdd(hsv.reshape(-1, 3), bins=HSV_BINS, range=((0, 1),) * 3)
    hist = hist.ravel()
    return np.sqrt(hist / hist.sum())


def hog(gray, cell=HOG_CELL, bins=HOG_BINS):
    """Shape: a histogram of edge directions in each cell, weighted by edge strength."""
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0

    h, w = gray.shape
    ch, cw = h // cell, w // cell
    mag, ang = mag[: ch * cell, : cw * cell], ang[: ch * cell, : cw * cell]

    pos = ang / (180.0 / bins) - 0.5
    lo = np.floor(pos).astype(np.int64)
    frac = pos - lo
    cell_idx = (np.arange(ch * cell)[:, None] // cell) * cw + (np.arange(cw * cell)[None, :] // cell)
    size = ch * cw * bins
    hist = np.bincount((cell_idx * bins + lo % bins).ravel(), (mag * (1 - frac)).ravel(), size)
    hist += np.bincount((cell_idx * bins + (lo + 1) % bins).ravel(), (mag * frac).ravel(), size)
    hist = hist.reshape(ch, cw, bins)

    blocks = np.concatenate(
        [hist[i : ch - 1 + i, j : cw - 1 + j] for i in (0, 1) for j in (0, 1)], axis=-1
    )
    blocks /= np.linalg.norm(blocks, axis=-1, keepdims=True) + 1e-6
    blocks = np.minimum(blocks, 0.2)
    blocks /= np.linalg.norm(blocks, axis=-1, keepdims=True) + 1e-6
    return blocks.ravel()


def _uniform_lut():
    """Map the 256 possible 8-bit LBP codes to 59 bins: 58 "uniform" patterns plus one bin for the rest."""
    lut = np.full(256, 58, dtype=np.int64)
    nxt = 0
    for code in range(256):
        bits = [(code >> k) & 1 for k in range(8)]
        transitions = sum(bits[k] != bits[(k + 1) % 8] for k in range(8))
        if transitions <= 2:
            lut[code] = nxt
            nxt += 1
    return lut


_LBP_LUT = _uniform_lut()
_NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def lbp_histogram(gray, grid=LBP_GRID):
    """Texture: each pixel gets an 8-bit code from comparing it with its 8 neighbors, then the codes are counted."""
    c = gray[1:-1, 1:-1]
    code = np.zeros(c.shape, dtype=np.int64)
    for k, (dy, dx) in enumerate(_NEIGHBORS):
        nb = gray[1 + dy : gray.shape[0] - 1 + dy, 1 + dx : gray.shape[1] - 1 + dx]
        code |= (nb >= c).astype(np.int64) << k
    code = _LBP_LUT[code]
    feats = []
    gh, gw = code.shape[0] // grid, code.shape[1] // grid
    for i in range(grid):
        for j in range(grid):
            patch = code[i * gh : (i + 1) * gh, j * gw : (j + 1) * gw]
            hist = np.bincount(patch.ravel(), minlength=59).astype(np.float64)
            feats.append(np.sqrt(hist / hist.sum()))
    return np.concatenate(feats)


def extract_features(img):
    """The full 2128-number feature vector for one PIL image."""
    img = _square(img, IMAGE_SIZE)
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    return np.concatenate([hsv_histogram(img), hog(gray), lbp_histogram(gray)]).astype(np.float32)


def features_from_path(path):
    return extract_features(load_image(path, IMAGE_SIZE * 2))


def batch_features(paths, n_jobs=-1):
    """Features for many files, spread over CPU cores. Returns an array of shape (len(paths), 2128)."""
    from joblib import Parallel, delayed

    rows = Parallel(n_jobs=n_jobs, batch_size=32)(delayed(features_from_path)(p) for p in paths)
    return np.stack(rows)
