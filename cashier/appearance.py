"""Appearance features for telling people apart from the down-tilted head camera (it mostly sees legs + shoes).

appearance_hist: HSV histogram (H 16 x S 8 bins, plus 8 V bins for dark/light clothes) of the lower 70 % of the box,
L1-normalised. hist_distance: Bhattacharyya distance (0 = same, 1 = nothing in common).
LEG_KPTS: COCO keypoint indices of knees and ankles (yolo pose models).
Used by cashier/person_cam.py on the robot and trained in tools/train_follow_reid.py.
"""
import cv2
import numpy as np

LEG_KPTS = [13, 14, 15, 16]


def appearance_hist(color_bgr, box):
    h, w = color_bgr.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    bw, bh = x1 - x0, y1 - y0
    x0, x1 = max(0, x0 + int(0.15 * bw)), min(w, x1 - int(0.15 * bw))
    y0, y1 = max(0, y0 + int(0.3 * bh)), min(h, y1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return np.full(16 * 8 + 8, 1.0 / (16 * 8 + 8), np.float32)
    hsv = cv2.cvtColor(color_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hs = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
    v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
    f = np.r_[hs / max(hs.sum(), 1), 0.5 * v / max(v.sum(), 1)].astype(np.float32)
    return f / f.sum()


def hist_distance(a, b):
    bc = float(np.sum(np.sqrt(np.clip(a, 0, None) * np.clip(b, 0, None))))
    return float(np.sqrt(max(0.0, 1.0 - bc)))



def _region_hist(color_bgr, x0, y0, x1, y1):
    h, w = color_bgr.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return np.full(16 * 8 + 8, 1.0 / (16 * 8 + 8), np.float32)
    hsv = cv2.cvtColor(color_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hs = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
    v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
    f = np.r_[hs / max(hs.sum(), 1), 0.5 * v / max(v.sum(), 1)].astype(np.float32)
    return f / f.sum()


def body_hist(color_bgr, box, part="upper"):
    """Same histogram as appearance_hist, for a WHOLE-body box (top-of-head camera, sees people level at 1-5 m).
    part="upper": shirt / jacket (18-50 % of the box height); "lower": trousers + shoes (55-100 %);
    middle 70 % of the width, so the background beside the body counts less."""
    x0, y0, x1, y1 = [float(v) for v in box]
    bw, bh = x1 - x0, y1 - y0
    a, b = (0.18, 0.50) if part == "upper" else (0.55, 1.0)
    return _region_hist(color_bgr, x0 + 0.15 * bw, y0 + a * bh, x1 - 0.15 * bw, y0 + b * bh)


def _region_lab(color_bgr, x0, y0, x1, y1, bins=(4, 6, 6)):
    """Lab colour histogram (lightness x green-red x blue-yellow), L1-normalised. Unlike the HSV histogram it keeps
    white vs dark-brown apart (both are low-saturation, so their hue/saturation histograms looked alike: 2026-11-25
    replay, a white shirt and a brown hoodie at 0.31 vs 0.34 from the same model)."""
    h, w = color_bgr.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
    n = bins[0] * bins[1] * bins[2]
    if x1 - x0 < 6 or y1 - y0 < 6:
        return np.full(n, 1.0 / n, np.float32)
    lab = cv2.cvtColor(color_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB)
    hst = cv2.calcHist([lab], [0, 1, 2], None, list(bins), [0, 256, 64, 192, 64, 192]).ravel()
    return (hst / max(hst.sum(), 1)).astype(np.float32)


def body_lab(color_bgr, box, part="upper"):
    """Like body_hist, Lab colour (see _region_lab)."""
    x0, y0, x1, y1 = [float(v) for v in box]
    bw, bh = x1 - x0, y1 - y0
    a, b = (0.18, 0.50) if part == "upper" else (0.55, 1.0)
    return _region_lab(color_bgr, x0 + 0.15 * bw, y0 + a * bh, x1 - 0.15 * bw, y0 + b * bh)
