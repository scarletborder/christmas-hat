"""Shared pseudo-label geometry: head bbox -> 3 keypoints (left_anchor, right_anchor, head_top)."""
import numpy as np

# MediaPipe face mesh oval contour indices
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
        378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
        162, 21, 54, 103, 67, 109]


def kpts_from_mediapipe(pts_px):
    """pts_px: (478, 3) landmark pixel coords (x, y, z). Returns 3x2 anchors + chin + face_h."""
    p = np.asarray(pts_px, dtype=np.float64)[:, :2]
    p10 = p[10]
    p152 = p[152]
    up = p10 - p152
    Hf = float(np.linalg.norm(up))
    if Hf < 1e-3:
        return None
    up = up / Hf
    right = np.array([-up[1], up[0]])  # viewer-right for upright face (image y down)
    oval = p[OVAL]
    down = (oval - p10) @ (-up)
    band = oval[(down > 0.12 * Hf) & (down < 0.48 * Hf)]
    if len(band) < 2:
        band = oval
    r = (band - p10) @ right
    left_pt = band[int(np.argmin(r))]
    right_pt = band[int(np.argmax(r))]
    center = (left_pt + right_pt) / 2
    half = (right_pt - left_pt) / 2
    # widen slightly: face mesh contour is skin, skull/hair is a bit wider
    left_a = center - half * 1.10
    right_a = center + half * 1.10
    head_top = p10 + up * (0.16 * Hf)
    return np.stack([left_a, right_a, head_top]), p152, Hf


def kpts_from_head_bbox(x1, y1, x2, y2, anchor_y=0.45, inset=0.05, top_inset=0.04):
    """Geometric 3 keypoints from a full-head bounding box (hair included)."""
    w = x2 - x1
    h = y2 - y1
    y = y1 + anchor_y * h
    left = np.array([x1 + inset * w, y])
    right = np.array([x2 - inset * w, y])
    top = np.array([(x1 + x2) / 2, y1 + top_inset * h])
    return np.stack([left, right, top])


def bbox_from_kpts(kpts, chin=None, expand_w=0.06, pad_top=0.08, pad_bottom=0.06):
    """Tight-ish head bbox around 3 keypoints (and optional chin point)."""
    pts = np.asarray(kpts, dtype=np.float64)
    w = float(np.linalg.norm(pts[1] - pts[0]))
    xs = pts[:, 0].copy()
    ys = pts[:, 1].copy()
    x1 = min(xs.min(), (pts[0][0] + pts[1][0]) / 2 - w * 0.5) - expand_w * w
    x2 = max(xs.max(), (pts[0][0] + pts[1][0]) / 2 + w * 0.5) + expand_w * w
    y1 = ys.min() - pad_top * w
    y2 = ys.max() + 0.55 * w  # below anchors roughly to chin level
    if chin is not None:
        y2 = max(y2, float(chin[1]) + pad_bottom * w)
    return x1, y1, x2, y2
