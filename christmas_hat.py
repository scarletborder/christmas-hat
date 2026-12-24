#!/usr/bin/env python3
"""Place a Christmas hat on every detected head in images and GIFs.

Runs a from-scratch YOLO26n-pose model (head + 3 keypoints:
0 left_anchor, 1 right_anchor, 2 head_top) loaded from a custom GGUF pair
(``christmas-head-pose.gguf`` + ``christmas-head-pose-mmproj.gguf``).

Pipeline (per colleague's design):
  * static images: Pillow open (RGBA flattened on white/gray) -> detect -> hat
  * GIFs: decode every frame with Pillow RGBA compositing (handles partial frame
    updates / disposal), flatten transparent bg, batch inference, IoU tracker
    for stable track ids, 1-2 frame gap interpolation, angle unwrap + One Euro
    filter smoothing, then render hats and save an animated GIF with the
    original frame durations.

Usage:
    python christmas_hat.py --input example --output output
    python christmas_hat.py --input example/foo.gif --output output --conf 0.3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))
from convert_to_gguf import PREFIX, load_split_gguf  # noqa: E402

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
GIF_EXTS = {".gif"}


# =============================================================================
# Model loading + inference
# =============================================================================
class PoseDetector:
    def __init__(self, model_path, mmproj_path, imgsz=640, conf=0.35, iou=0.5,
                 device="cpu", max_det=50):
        from ultralytics.nn.tasks import PoseModel

        sd, kv = load_split_gguf(model_path, mmproj_path)
        yaml_dict = json.loads(kv[PREFIX + "model_yaml"])
        names = json.loads(kv[PREFIX + "names"])
        kpt_shape = tuple(int(v) for v in kv[PREFIX + "kpt_shape"])
        self.nc = len(names)
        self.names = names
        self.kpt_shape = kpt_shape
        self.flip_idx = kv.get(PREFIX + "flip_idx", [1, 0, 2])
        self.meta_imgsz = int(kv.get(PREFIX + "imgsz", imgsz))
        self.end2end = bool(kv.get(PREFIX + "end2end", False))
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.max_det = max_det
        self.device = device

        model = PoseModel(yaml_dict, ch=3, nc=self.nc, data_kpt_shape=kpt_shape)
        model.load_state_dict(sd, strict=True)
        model.float().eval().to(device)
        self.model = model

    @staticmethod
    def letterbox(img_bgr, imgsz):
        H, W = img_bgr.shape[:2]
        r = min(imgsz / H, imgsz / W)
        nw, nh = int(round(W * r)), int(round(H * r))
        dw, dh = (imgsz - nw) / 2, (imgsz - nh) / 2
        im = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT,
                                value=(114, 114, 114))
        x = np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1)).astype(np.float32) / 255.0
        return x, (nh / H, nw / W), (left, top)

    def detect_batch(self, imgs_bgr, conf=None, iou=None):
        """imgs_bgr: list of uint8 BGR images. Returns list of dicts per image:
        {'bbox': (n,4) xyxy in orig pixels, 'conf': (n,), 'kpts': (n,K,2), 'kpt_conf': (n,K)}"""
        from ultralytics.utils import nms, ops

        conf = self.conf if conf is None else conf
        iou = self.iou if iou is None else iou
        if not imgs_bgr:
            return []
        xs, metas = [], []
        for im in imgs_bgr:
            x, gain, pad = self.letterbox(im, self.imgsz)
            xs.append(x)
            metas.append((im.shape[:2], gain, pad))
        batch = torch.from_numpy(np.stack(xs)).to(self.device)
        with torch.no_grad():
            out = self.model(batch)
        y = out[0] if isinstance(out, (tuple, list)) else out
        y = y.float().cpu()
        preds = nms.non_max_suppression(y, conf, iou, max_det=self.max_det, nc=self.nc,
                                        end2end=self.end2end)
        results = []
        for p, (orig_shape, (gain_y, gain_x), pad) in zip(preds, metas):
            if p is None or len(p) == 0:
                results.append({"bbox": np.zeros((0, 4), np.float32),
                                "conf": np.zeros((0,), np.float32),
                                "kpts": np.zeros((0, 3, 2), np.float32),
                                "kpt_conf": np.zeros((0, 3), np.float32)})
                continue
            p = p.float()
            n = len(p)
            # boxes: letterbox xyxy -> original xyxy (same as ultralytics Predictor.postprocess)
            bbox = ops.scale_boxes((self.imgsz, self.imgsz), p[:, :4].clone(), orig_shape,
                                   ratio_pad=((gain_y, gain_x), pad)).numpy()
            kraw = p[:, 6:6 + 3 * 3].reshape(n, 3, 3).clone()
            kxy = kraw[:, :, :2]
            # keypoints: letterbox pixel -> original pixel (note: ultralytics scale_coords
            # only handles (x, y) channels, not boxes, hence the manual gain/pad)
            kxy = (kxy - torch.tensor(pad, dtype=torch.float32)) / torch.tensor([gain_x, gain_y])
            results.append({
                "bbox": bbox.astype(np.float32),
                "conf": p[:, 4].numpy().astype(np.float32),
                "kpts": kxy.numpy().astype(np.float32),
                "kpt_conf": kraw[:, :, 2].numpy().astype(np.float32),
            })
        return results


# =============================================================================
# Head geometry
# =============================================================================
def head_frame(kpts, kpt_conf=None, min_kpt_conf=0.0):
    """kpts: (3,2) [left_anchor, right_anchor, head_top] in pixels.
    Returns dict(mid, theta, w, h, valid). theta = atan2(y1-y0, x1-x0) in the
    anchor frame after making sure `up` points towards head_top (360 deg)."""
    left = np.asarray(kpts[0], np.float64)
    right = np.asarray(kpts[1], np.float64)
    top = np.asarray(kpts[2], np.float64)
    mid = 0.5 * (left + right)
    v = right - left
    w = float(np.hypot(v[0], v[1]))
    if w < 1e-3:
        return None
    theta = math.atan2(v[1], v[0])
    up = np.array([v[1], -v[0]], np.float64) / w  # (v_y, -v_x)
    h = float(np.dot(top - mid, up))
    if h < 0:  # anchors are swapped relative to head_top -> flip frame by 180 deg
        left, right = right, left
        v = -v
        theta = math.atan2(v[1], v[0])
        up = -up
        h = -h
    return {"mid": mid, "theta": theta, "w": w, "h": h}


# =============================================================================
# Hat rendering
# =============================================================================
class HatRenderer:
    """Loads hat.png, finds its white fluffy brim, and warps the hat so that the
    brim's bottom-centre sits on the head anchor midpoint, brim width = scale x
    anchor distance, rotated by theta."""

    def __init__(self, hat_path, scale=1.12, drop=0.0, rot_offset_deg=0.0,
                 brim_frac=0.52, size_factor=1.0):
        im = Image.open(hat_path).convert("RGBA")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        rgb, alpha = arr[..., :3], arr[..., 3]
        H, W = alpha.shape
        # near-white, low-saturation, opaque pixels in the lower part = fluffy brim
        mn = rgb.min(axis=2)
        mx = rgb.max(axis=2)
        white = (mn > 0.74) & ((mx - mn) < 0.16) & (alpha > 0.5)
        yy = np.arange(H)[:, None] * np.ones((1, W), dtype=int)
        mask = white & (yy >= int(H * brim_frac))
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            raise RuntimeError(f"could not find white brim in {hat_path}")
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        self.brim_bbox = (x0, y0, x1, y1)
        self.brim_w = max(x1 - x0, 1.0)
        self.anchor = np.array([0.5 * (x0 + x1), y1], np.float64)  # brim bottom-centre
        self.scale = scale
        self.size_factor = size_factor
        self.drop = drop
        self.rot_offset = math.radians(rot_offset_deg)
        # premultiplied RGBA for clean alpha compositing / resizing
        self.pm = np.concatenate([rgb * alpha[..., None], alpha[..., None]], axis=2).astype(np.float32)
        self.hat_h, self.hat_w = H, W

    def _scaled(self, s):
        nw = max(2, int(round(self.hat_w * s)))
        nh = max(2, int(round(self.hat_h * s)))
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        pm = cv2.resize(self.pm, (nw, nh), interpolation=interp)
        ax = self.anchor[0] * nw / self.hat_w
        ay = self.anchor[1] * nh / self.hat_h
        return pm, ax, ay

    def render(self, canvas, mid, theta, anchor_w):
        """canvas: float32 HxWx3 RGB in [0,1], modified in place."""
        target_w = anchor_w * self.scale * self.size_factor
        s = target_w / self.brim_w
        if s <= 0.01 or not np.isfinite(s):
            return
        pm, ax, ay = self._scaled(s)
        th = theta + self.rot_offset
        c, sn = math.cos(th), math.sin(th)
        # drop: move hat down along head's "down" direction (-up) = (-sin th, cos th)
        dx, dy = -sn * (self.drop * anchor_w), c * (self.drop * anchor_w)
        px, py = mid[0] + dx, mid[1] + dy
        tx = px - (c * ax - sn * ay)
        ty = py - (sn * ax + c * ay)
        M = np.array([[c, -sn, tx], [sn, c, ty]], dtype=np.float64)
        H, W = canvas.shape[:2]
        warped = cv2.warpAffine(pm, M, (W, H), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        a = warped[..., 3:4]
        canvas *= (1.0 - a)
        canvas += warped[..., :3]
        np.clip(canvas, 0.0, 1.0, out=canvas)


# =============================================================================
# Smoothing / tracking
# =============================================================================
class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_prev is None or self.t_prev is None or t <= self.t_prev:
            self.x_prev = float(x)
            self.t_prev = float(t) if self.t_prev is None else self.t_prev
            return float(x)
        dt = t - self.t_prev
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev = float(x_hat)
        self.dx_prev = dx_hat
        self.t_prev = float(t)
        return float(x_hat)


def iou(a, b):
    x0 = max(a[0], b[0]); y0 = max(a[1], b[1])
    x1 = min(a[2], b[2]); y1 = min(a[3], b[3])
    iw = max(0.0, x1 - x0); ih = max(0.0, y1 - y0)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class IoUTracker:
    """Greedy IoU association producing stable track ids."""

    def __init__(self, iou_thresh=0.3, max_age=4):
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.tracks = {}  # id -> {'frames': {fi: dict}, 'bbox': arr, 'last_fi': int}
        self.next_id = 0

    def update(self, fi, dets):
        """dets: list of dicts with keys bbox, conf, feat (head_frame dict)."""
        active = [tid for tid, tr in self.tracks.items() if fi - tr["last_fi"] <= self.max_age]
        pairs = []
        for tid in active:
            tb = self.tracks[tid]["bbox"]
            for di, d in enumerate(dets):
                pairs.append((iou(tb, d["bbox"]), tid, di))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for ov, tid, di in pairs:
            if ov < self.iou_thresh or tid in used_t or di in used_d:
                continue
            used_t.add(tid); used_d.add(di)
            tr = self.tracks[tid]
            tr["frames"][fi] = dict(dets[di]["feat"], bbox=dets[di]["bbox"], conf=dets[di]["conf"])
            tr["bbox"] = dets[di]["bbox"]
            tr["last_fi"] = fi
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {"frames": {fi: dict(d["feat"], bbox=d["bbox"], conf=d["conf"])},
                                "bbox": d["bbox"], "last_fi": fi}
        return {tid: self.tracks[tid] for tid in active}


def interp_gaps(frames, n_frames, max_gap=2, edge_fill=True):
    """frames: dict fi -> feat dict. Fill interior gaps <= max_gap by linear
    interpolation (angles by shortest path); optionally hold edges."""
    keys = sorted(frames.keys())
    out = dict(frames)
    for a, b in zip(keys[:-1], keys[1:]):
        gap = b - a - 1
        if gap <= 0 or gap > max_gap:
            continue
        fa, fb = frames[a], frames[b]
        dth = math.atan2(math.sin(fb["theta"] - fa["theta"]), math.cos(fb["theta"] - fa["theta"]))
        for fi in range(a + 1, b):
            u = (fi - a) / (b - a)
            out[fi] = {
                "mid": (1 - u) * fa["mid"] + u * fb["mid"],
                "theta": fa["theta"] + u * dth,
                "w": (1 - u) * fa["w"] + u * fb["w"],
                "h": (1 - u) * fa["h"] + u * fb["h"],
                "conf": (1 - u) * fa["conf"] + u * fb["conf"],
                "interp": True,
            }
    if edge_fill and keys:
        a = keys[0]
        for fi in range(max(0, a - max_gap), a):
            f = dict(frames[a]); f["interp"] = True; out[fi] = f
        b = keys[-1]
        for fi in range(b + 1, min(n_frames, b + 1 + max_gap)):
            f = dict(frames[b]); f["interp"] = True; out[fi] = f
    return out


def smooth_track(frames, times, use_smoothing=True):
    """Apply angle unwrap + One Euro filters over a track's frames.
    frames: dict fi -> feat. Returns dict fi -> smoothed feat."""
    keys = sorted(frames.keys())
    if not keys:
        return {}
    mid_x = np.array([frames[k]["mid"][0] for k in keys], np.float64)
    mid_y = np.array([frames[k]["mid"][1] for k in keys], np.float64)
    wid = np.array([frames[k]["w"] for k in keys], np.float64)
    hgt = np.array([frames[k]["h"] for k in keys], np.float64)
    th = np.unwrap(np.array([frames[k]["theta"] for k in keys], np.float64))
    if use_smoothing:
        fx = OneEuroFilter(1.0, 0.02)
        fy = OneEuroFilter(1.0, 0.02)
        fw = OneEuroFilter(0.8, 0.01)
        fh = OneEuroFilter(0.8, 0.01)
        ft = OneEuroFilter(0.8, 0.4)
        sx = [fx(v, times[k]) for v, k in zip(mid_x, keys)]
        sy = [fy(v, times[k]) for v, k in zip(mid_y, keys)]
        sw = [fw(v, times[k]) for v, k in zip(wid, keys)]
        sh = [fh(v, times[k]) for v, k in zip(hgt, keys)]
        st = [ft(v, times[k]) for v, k in zip(th, keys)]
    else:
        sx, sy, sw, sh, st = mid_x.tolist(), mid_y.tolist(), wid.tolist(), hgt.tolist(), th.tolist()
    out = {}
    for i, k in enumerate(keys):
        out[k] = {"mid": np.array([sx[i], sy[i]], np.float64), "theta": float(st[i]),
                  "w": float(sw[i]), "h": float(sh[i])}
    return out


# =============================================================================
# Frame I/O
# =============================================================================
def pil_to_rgb_float(im):
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return arr.copy()


def flatten_rgba(rgba_img, bg=255):
    arr = np.asarray(rgba_img.convert("RGBA"), dtype=np.float32)
    a = arr[..., 3:4] / 255.0
    rgb = arr[..., :3] * a + float(bg) * (1.0 - a)
    return np.clip(rgb / 255.0, 0.0, 1.0).astype(np.float32)


def float_to_bgr8(rgb):
    bgr = (rgb[..., ::-1] * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(bgr)


def load_static_frames(path, bg=255):
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgb = flatten_rgba(im, bg)
    else:
        rgb = pil_to_rgb_float(im.convert("RGB"))
    return [rgb], [100]


def load_gif_frames(path, bg=255):
    im = Image.open(path)
    n = getattr(im, "n_frames", 1)
    loop = im.info.get("loop", 0)
    frames, durations = [], []
    for i in range(n):
        im.seek(i)
        rgba = im.convert("RGBA")  # Pillow composites incremental updates/disposal
        frames.append(flatten_rgba(rgba, bg))
        durations.append(int(im.info.get("duration", 100) or 100))
    return frames, durations, loop


# =============================================================================
# Debug drawing
# =============================================================================
def draw_debug(rgb, dets, frames_feats):
    im = (rgb * 255.0).astype(np.uint8)[:, :, ::-1].copy()
    for d in dets:
        x0, y0, x1, y1 = [int(v) for v in d["bbox"]]
        cv2.rectangle(im, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.putText(im, f'{d["conf"]:.2f}', (x0, max(12, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        k = d["kpts"]
        for j, col in enumerate([(0, 0, 255), (255, 0, 0), (0, 255, 255)]):
            cv2.circle(im, (int(k[j][0]), int(k[j][1])), 4, col, -1)
        cv2.line(im, (int(k[0][0]), int(k[0][1])), (int(k[1][0]), int(k[1][1])),
                 (0, 255, 255), 1, cv2.LINE_AA)
    for f in frames_feats:
        mid = f["mid"]
        th = f["theta"]
        up = np.array([math.sin(th), -math.cos(th)])
        tip = mid + up * f["h"]
        cv2.circle(im, (int(round(mid[0])), int(round(mid[1]))), 3, (255, 0, 255), -1)
        cv2.line(im, (int(round(mid[0])), int(round(mid[1]))),
                 (int(round(tip[0])), int(round(tip[1]))), (255, 0, 255), 1, cv2.LINE_AA)
    return im[:, :, ::-1]


# =============================================================================
# Processing
# =============================================================================
def process_static(path, out_path, detector, hat, args, debug_dir=None, json_dir=None):
    frames, _ = load_static_frames(path, args.bg)
    rgb = frames[0]
    dets = detector.detect_batch([float_to_bgr8(rgb)], conf=args.conf, iou=args.iou)[0]
    feats = []
    for i in range(len(dets["conf"])):
        f = head_frame(dets["kpts"][i], dets["kpt_conf"][i])
        if f is None:
            continue
        if f["w"] < args.min_head_px:
            continue
        f["conf"] = float(dets["conf"][i])
        f["bbox"] = dets["bbox"][i]
        f["kpts"] = dets["kpts"][i]
        feats.append(f)
    feats.sort(key=lambda f: f["w"])  # small first, big last
    canvas = rgb.copy()
    for f in feats:
        hat.render(canvas, f["mid"], f["theta"], f["w"])
    out_u8 = (canvas * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
    Image.fromarray(out_u8).save(out_path)
    info = {
        "file": os.path.basename(path), "output": os.path.basename(out_path),
        "type": "image", "size": [int(rgb.shape[1]), int(rgb.shape[0])],
        "heads": [{
            "conf": round(f["conf"], 4),
            "bbox": [round(float(v), 1) for v in f["bbox"]],
            "mid": [round(float(f["mid"][0]), 1), round(float(f["mid"][1]), 1)],
            "theta_deg": round(math.degrees(f["theta"]), 1),
            "anchor_w": round(f["w"], 1), "head_h": round(f["h"], 1),
            "kpts": [[round(float(v), 1) for v in p] for p in f["kpts"]],
        } for f in feats],
    }
    if debug_dir:
        dbg = draw_debug(rgb, [{"bbox": f["bbox"], "conf": f["conf"], "kpts": f["kpts"]}
                               for f in feats], feats)
        os.makedirs(debug_dir, exist_ok=True)
        Image.fromarray(dbg).save(os.path.join(debug_dir, os.path.basename(path) + ".dbg.png"))
    if json_dir:
        os.makedirs(json_dir, exist_ok=True)
        with open(os.path.join(json_dir, os.path.splitext(os.path.basename(path))[0] + ".json"),
                  "w", encoding="utf-8") as fh:
            json.dump(info, fh, ensure_ascii=False, indent=2)
    return info


def process_gif(path, out_path, detector, hat, args, debug_dir=None, json_dir=None):
    frames, durations, loop = load_gif_frames(path, args.bg)
    n = len(frames)
    bgr_frames = [float_to_bgr8(f) for f in frames]
    dets_per_frame = []
    bs = max(1, args.batch)
    for i in range(0, n, bs):
        dets_per_frame.extend(detector.detect_batch(bgr_frames[i:i + bs], conf=args.conf, iou=args.iou))

    tracker = IoUTracker(iou_thresh=args.track_iou, max_age=args.track_max_age)
    for fi in range(n):
        dets = []
        d = dets_per_frame[fi]
        for k in range(len(d["conf"])):
            f = head_frame(d["kpts"][k], d["kpt_conf"][k])
            if f is None or f["w"] < args.min_head_px:
                continue
            f["conf"] = float(d["conf"][k])
            f["bbox"] = d["bbox"][k]
            dets.append({"bbox": d["bbox"][k], "conf": float(d["conf"][k]), "feat": f})
        dets.sort(key=lambda x: -x["conf"])
        tracker.update(fi, dets)

    # cumulative timestamps in seconds
    times = np.concatenate([[0.0], np.cumsum(np.array(durations, np.float64) / 1000.0)])
    t_of = {fi: float(times[fi]) for fi in range(n)}

    # filter tracks: length + mean conf
    tracks = {}
    for tid, tr in tracker.tracks.items():
        raw = tr["frames"]
        if len(raw) < args.min_track_len and n > args.min_track_len:
            continue
        mc = float(np.mean([v["conf"] for v in raw.values()]))
        if mc < args.min_track_conf:
            continue
        filled = interp_gaps(raw, n, max_gap=args.max_gap, edge_fill=not args.no_edge_fill)
        smoothed = smooth_track(filled, t_of, use_smoothing=not args.no_smooth)
        tracks[tid] = {"raw_len": len(raw), "mean_conf": mc, "frames": smoothed,
                       "filled": len(filled)}

    canvas_frames = [f.copy() for f in frames]
    for tid, tr in tracks.items():
        for fi, f in tr["frames"].items():
            if 0 <= fi < n:
                hat.render(canvas_frames[fi], f["mid"], f["theta"], f["w"])

    out_u8 = [(c * 255.0 + 0.5).clip(0, 255).astype(np.uint8) for c in canvas_frames]
    pil_frames = [Image.fromarray(u) for u in out_u8]
    save_kwargs = dict(save_all=True, append_images=pil_frames[1:], duration=durations,
                       loop=loop, disposal=2, optimize=False)
    if len(pil_frames) == 1:
        pil_frames[0].save(out_path)
    else:
        pil_frames[0].save(out_path, **save_kwargs)

    info = {
        "file": os.path.basename(path), "output": os.path.basename(out_path), "type": "gif",
        "size": [int(frames[0].shape[1]), int(frames[0].shape[0])], "n_frames": n,
        "loop": loop, "total_ms": int(sum(durations)),
        "tracks": [{
            "track_id": tid, "detected_frames": tr["raw_len"],
            "used_frames": tr["filled"], "mean_conf": round(tr["mean_conf"], 4),
            "frames": sorted(int(k) for k in tr["frames"].keys()),
        } for tid, tr in sorted(tracks.items())],
    }
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        dbg_frames = []
        for fi in range(n):
            feats = [dict(f, kpts=None) for tid, tr in tracks.items()
                     if fi in tr["frames"] for f in [tr["frames"][fi]]]
            # draw raw detections + smoothed frames
            d = dets_per_frame[fi]
            dl = [{"bbox": d["bbox"][k], "conf": float(d["conf"][k]), "kpts": d["kpts"][k]}
                  for k in range(len(d["conf"]))]
            dbg_frames.append(Image.fromarray(draw_debug(frames[fi], dl, feats)))
        base = os.path.splitext(os.path.basename(path))[0]
        dbg_frames[0].save(os.path.join(debug_dir, base + ".dbg.gif"), save_all=True,
                           append_images=dbg_frames[1:], duration=durations, loop=loop)
    if json_dir:
        os.makedirs(json_dir, exist_ok=True)
        with open(os.path.join(json_dir, os.path.splitext(os.path.basename(path))[0] + ".json"),
                  "w", encoding="utf-8") as fh:
            json.dump(info, fh, ensure_ascii=False, indent=2)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="example", help="image/gif file or directory")
    ap.add_argument("--output", default="output", help="output directory")
    ap.add_argument("--hat", default="hat.png")
    ap.add_argument("--model", default="models/gguf/christmas-head-pose.gguf")
    ap.add_argument("--mmproj", default="models/gguf/christmas-head-pose-mmproj.gguf")
    ap.add_argument("--imgsz", type=int, default=640,
                    help="inference size (model fine-tuned at 640; 480 is ~1.8x faster on CPU and "
                         "slightly better on low-res GIF frames)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bg", type=float, default=255.0, help="background value for transparent pixels")
    ap.add_argument("--min-head-px", type=float, default=6.0, help="min anchor distance in px")
    ap.add_argument("--hat-scale", type=float, default=1.12, help="brim width / anchor distance")
    ap.add_argument("--hat-size", type=float, default=1.0,
                    help="relative size multiplier of the hat (constant; 1.0 = current default size)")
    ap.add_argument("--hat-drop", type=float, default=0.0, help="push hat down by fraction of anchor width")
    ap.add_argument("--hat-rot", type=float, default=0.0, help="extra rotation offset in degrees")
    # gif post-processing
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--track-iou", type=float, default=0.3)
    ap.add_argument("--track-max-age", type=int, default=4)
    ap.add_argument("--min-track-len", type=int, default=2)
    ap.add_argument("--min-track-conf", type=float, default=0.0)
    ap.add_argument("--max-gap", type=int, default=2)
    ap.add_argument("--no-edge-fill", action="store_true")
    ap.add_argument("--no-smooth", action="store_true")
    ap.add_argument("--debug", action="store_true", help="write debug visualisations")
    ap.add_argument("--json", action="store_true", help="write per-file JSON results")
    args = ap.parse_args()
    if args.hat_size <= 0:
        ap.error("--hat-size must be a positive constant")

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    detector = PoseDetector(args.model, args.mmproj, imgsz=args.imgsz, conf=args.conf,
                            iou=args.iou, device=args.device)
    hat = HatRenderer(args.hat, scale=args.hat_scale, drop=args.hat_drop,
                      rot_offset_deg=args.hat_rot, size_factor=args.hat_size)

    inp = args.input
    files = []
    if os.path.isdir(inp):
        for fn in sorted(os.listdir(inp)):
            ext = os.path.splitext(fn)[1].lower()
            if ext in IMG_EXTS or ext in GIF_EXTS:
                files.append(os.path.join(inp, fn))
    else:
        files = [inp]
    os.makedirs(args.output, exist_ok=True)
    debug_dir = os.path.join(args.output, "debug") if args.debug else None
    json_dir = os.path.join(args.output, "json") if args.json else None

    t0 = time.time()
    results = []
    for path in files:
        ext = os.path.splitext(path)[1].lower()
        base = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(args.output, base + ("_hat.gif" if ext in GIF_EXTS else "_hat.png"))
        if ext in GIF_EXTS:
            info = process_gif(path, out_path, detector, hat, args, debug_dir, json_dir)
            print(f"[gif] {os.path.basename(path)}: {info['n_frames']} frames, "
                  f"{len(info['tracks'])} track(s) -> {out_path}")
            for tr in info["tracks"]:
                print(f"      track {tr['track_id']}: detected {tr['detected_frames']} frames, "
                      f"used {tr['used_frames']}, mean_conf {tr['mean_conf']:.2f}")
        else:
            info = process_static(path, out_path, detector, hat, args, debug_dir, json_dir)
            print(f"[img] {os.path.basename(path)}: {len(info['heads'])} head(s) -> {out_path}")
            for h in info["heads"]:
                print(f"      conf {h['conf']:.2f} mid {h['mid']} theta {h['theta_deg']} w {h['anchor_w']}")
        results.append(info)
    if json_dir:
        with open(os.path.join(json_dir, "_all.json"), "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"done: {len(files)} file(s) in {time.time() - t0:.1f}s -> {args.output}")


if __name__ == "__main__":
    main()
