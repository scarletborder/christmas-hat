"""Build the head-pose dataset (images + YOLO pose labels) locally.

Sources:
  1. WIDER FACE (real faces) -> MediaPipe FaceLandmarker 3-point pseudo-labels.
  2. CrowdHuman subset (occluded / back-of-head / helmeted heads) -> CrowdHuman head detector bbox -> geometric keypoints.
  3. deepghs/anime_head_detection v2.0 (anime heads) -> provided head bbox -> geometric keypoints.
  4. Chibi / Touhou extras -> deepghs anime head detector bbox -> geometric keypoints.
  5. Synthetic GIF-like degraded / sticker-crop variants of the above.

Label format (YOLO pose):
  class cx cy w h x0 y0 v0 x1 y1 v1 x2 y2 v2   (all normalized)
Keypoints: 0=left_anchor, 1=right_anchor, 2=head_top
"""
import glob
import json
import math
import os
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_utils import bbox_from_kpts, kpts_from_head_bbox, kpts_from_mediapipe, OVAL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "head_pose")
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ---------- helpers ----------

def imread_rgb(path):
    """Read image as RGB uint8, handling RGBA/transparency by compositing on white."""
    im = Image.open(path)
    if getattr(im, "n_frames", 1) > 1:
        im.seek(0)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg.convert("RGB")
    else:
        im = im.convert("RGB")
    return np.array(im)[:, :, ::-1].copy()  # BGR for cv2


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def save_sample(split, name, img, boxes):
    """boxes: list of (kpts 3x2 pixel, bbox x1,y1,x2,y2 pixel). Writes image + label."""
    H, W = img.shape[:2]
    lines = []
    for kpts, (x1, y1, x2, y2) in boxes:
        x1, x2 = max(0.0, min(W, x1)), max(0.0, min(W, x2))
        y1, y2 = max(0.0, min(H, y1)), max(0.0, min(H, y2))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        kp = np.clip(kpts, [0, 0], [W - 1, H - 1])
        vals = [0, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H]
        for p in kp:
            vals += [p[0] / W, p[1] / H, 2]
        lines.append(" ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in vals))
    if not lines:
        return False
    d_img = os.path.join(OUT, "images", split)
    d_lbl = os.path.join(OUT, "labels", split)
    os.makedirs(d_img, exist_ok=True)
    os.makedirs(d_lbl, exist_ok=True)
    cv2.imwrite(os.path.join(d_img, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(os.path.join(d_lbl, name + ".txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return True


# ---------- MediaPipe ----------
def make_landmarker():
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=os.path.join(ROOT, "models", "face_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=3,
        min_face_detection_confidence=0.25,
        min_face_presence_confidence=0.25,
    )
    return mp, vision, vision.FaceLandmarker.create_from_options(opts)


def mp_detect_box(mp, lm, img, box, expand=1.7, min_side=224):
    """Run MediaPipe on a crop around box (x,y,w,h). Returns kpts 3x2, chin, bbox or None."""
    H, W = img.shape[:2]
    x, y, w, h = box[:4]
    cx, cy = x + w / 2, y + h / 2
    cw, ch = int(max(w, h) * expand), int(max(w, h) * expand)
    x1 = max(0, int(cx - cw / 2)); y1 = max(0, int(cy - ch / 2))
    x2 = min(W, x1 + cw); y2 = min(H, y1 + ch)
    x1, y1 = max(0, x2 - cw), max(0, y2 - ch)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    ch_, cw_ = crop.shape[:2]
    scale = max(1.0, min_side / min(ch_, cw_))
    if scale > 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = lm.detect(mpimg)
    if not res.face_landmarks:
        return None
    target = (x, y, x + w, y + h)
    best = None
    for fl in res.face_landmarks:
        pts = np.array([[l.x * crop.shape[1], l.y * crop.shape[0], l.z] for l in fl], dtype=np.float64)
        r = kpts_from_mediapipe(pts)
        if r is None:
            continue
        kpts, chin, Hf = r
        kpts = kpts / scale + np.array([x1, y1])
        chin = chin / scale + np.array([x1, y1])
        oval = (pts[OVAL][:, :2] / scale + np.array([x1, y1]))
        ob = (oval[:, 0].min(), oval[:, 1].min(), oval[:, 0].max(), oval[:, 1].max())
        s = iou(ob, target)
        if best is None or s > best[0]:
            best = (s, kpts, chin, Hf / scale)
    if best is None or best[0] < 0.15:
        return None
    _, kpts, chin, Hf = best
    # sanity: face height should be comparable to annotated box size
    if not (0.35 * max(w, h) < Hf < 2.5 * max(w, h)):
        return None
    x1b, y1b, x2b, y2b = bbox_from_kpts(kpts, chin=chin)
    return kpts, chin, (x1b, y1b, x2b, y2b)


def parse_wider():
    lines = open(os.path.join(ROOT, "data/extracted/wider_split/wider_face_split/wider_face_train_bbx_gt.txt")).read().splitlines()
    ann = {}
    i = 0
    while i < len(lines):
        name = lines[i].strip(); i += 1
        if not name:
            continue
        n = int(lines[i]); i += 1
        boxes = []
        for _ in range(n):
            parts = list(map(int, lines[i].split())); i += 1
            boxes.append(parts)
        if n == 0 and i < len(lines) and lines[i].strip() == "0 0 0 0 0 0 0 0 0 0":
            i += 1
        ann[name] = boxes
    return ann


# ---------- detectors ----------
def load_detectors():
    from ultralytics import YOLO
    anime = YOLO(os.path.join(ROOT, "models/deepghs/head_detect_v2.0_s_yv11/model.pt"))
    human = YOLO(os.path.join(ROOT, "models/wesjos/best.pt"))
    return anime, human


def det_boxes(model, img, conf=0.35, imgsz=640):
    r = model.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    xyxy = r.boxes.xyxy.cpu().numpy()
    cf = r.boxes.conf.cpu().numpy()
    return [(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c)) for b, c in zip(xyxy, cf)]


_NSFW = None


def nsfw_score(pil_img):
    """Probability that a PIL image is NSFW (Falconsai ViT classifier)."""
    global _NSFW
    if _NSFW is None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        name = "Falconsai/nsfw_image_detection"
        proc = AutoImageProcessor.from_pretrained(name)
        model = AutoModelForImageClassification.from_pretrained(name).eval()
        _NSFW = (proc, model, torch)
    proc, model, torch = _NSFW
    inp = proc(images=pil_img.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        logits = model(**inp).logits
    return float(torch.softmax(logits, dim=-1)[0, 1])


# ---------- sources ----------
def build_wider(mp, lm, n_train=1000, n_val=100, log=print):
    ann = parse_wider()
    names = sorted(ann.keys())
    random.Random(SEED).shuffle(names)
    stats = {"train": 0, "val": 0, "inst": 0, "tried": 0}
    done = 0
    for name in names:
        if stats["train"] >= n_train and stats["val"] >= n_val:
            break
        split = "val" if stats["val"] < n_val and done % 10 == 0 else "train"
        if split == "train" and stats["train"] >= n_train:
            split = "val"
        if split == "val" and stats["val"] >= n_val:
            split = "train"
        img = imread_rgb(os.path.join(ROOT, "data/extracted/wider/WIDER_train/images", name))
        H, W = img.shape[:2]
        boxes_out = []
        stats["tried"] += 1
        for b in ann[name]:
            x, y, w, h = b[:4]
            if w < 24 or h < 24 or b[9] == 1:
                continue
            r = mp_detect_box(mp, lm, img, b)
            if r is None:
                continue
            kpts, chin, bbox = r
            # keep only meaningful size
            if np.linalg.norm(kpts[1] - kpts[0]) < 14:
                continue
            boxes_out.append((kpts, bbox))
        if boxes_out:
            ok = save_sample(split, f"wider_{done:05d}", img, boxes_out)
            if ok:
                stats[split] += 1
                stats["inst"] += len(boxes_out)
        done += 1
        if done % 50 == 0:
            log(f"  wider done={done} {stats}")
    log(f"WIDER: {stats}")
    return stats


def build_crowdhuman(human, n_train=170, n_val=30, log=print):
    files = sorted(glob.glob(os.path.join(ROOT, "data/raw/crowdhuman_sub/Images/*")))
    random.Random(SEED + 1).shuffle(files)
    stats = {"train": 0, "val": 0, "inst": 0}
    for i, p in enumerate(files):
        if stats["train"] >= n_train and stats["val"] >= n_val:
            break
        split = "val" if stats["val"] < n_val and i % 7 == 0 else "train"
        if split == "train" and stats["train"] >= n_train:
            continue
        if split == "val" and stats["val"] >= n_val:
            continue
        try:
            img = imread_rgb(p)
        except Exception:
            continue
        H, W = img.shape[:2]
        boxes_out = []
        for (x1, y1, x2, y2, c) in det_boxes(human, img, conf=0.35, imgsz=640):
            bw, bh = x2 - x1, y2 - y1
            if bw < 20 or bh < 20:
                continue
            if not (0.45 < bw / bh < 2.2):
                continue
            if bw > 0.9 * W or bh > 0.9 * H:
                continue
            kpts = kpts_from_head_bbox(x1, y1, x2, y2)
            boxes_out.append((kpts, (x1 - 0.04 * bw, y1 - 0.04 * bh, x2 + 0.04 * bw, y2 + 0.04 * bh)))
        if boxes_out and save_sample(split, f"crowd_{i:04d}", img, boxes_out):
            stats[split] += 1
            stats["inst"] += len(boxes_out)
    log(f"CrowdHuman: {stats}")
    return stats


def build_anime(n_train=1450, n_val=150, log=print):
    img_dir = os.path.join(ROOT, "data/extracted/anime_head/train/images")
    lbl_dir = os.path.join(ROOT, "data/extracted/anime_head/train/labels")
    imgs = sorted(glob.glob(os.path.join(img_dir, "*")))
    random.Random(SEED + 2).shuffle(imgs)
    stats = {"train": 0, "val": 0, "inst": 0, "tried": 0}
    for p in imgs:
        if stats["train"] >= n_train and stats["val"] >= n_val:
            break
        stem = os.path.splitext(os.path.basename(p))[0]
        lp = os.path.join(lbl_dir, stem + ".txt")
        if not os.path.exists(lp):
            continue
        rows = [list(map(float, l.split())) for l in open(lp).read().splitlines() if l.strip()]
        if not rows:
            continue
        try:
            im = Image.open(p)
            W0, H0 = im.size
        except Exception:
            continue
        if min(W0, H0) < 200:
            continue
        try:
            if nsfw_score(im) > 0.5:
                stats.setdefault("nsfw_skipped", 0)
                stats["nsfw_skipped"] += 1
                continue
        except Exception as e:
            log(f"  nsfw check failed: {e}")
        # count boxes large enough to matter
        big = []
        for r in rows:
            cx, cy, bw, bh = r[1] * W0, r[2] * H0, r[3] * W0, r[4] * H0
            if bw < 28 or bh < 28:
                continue
            if bw > 0.92 * W0 or bh > 0.92 * H0:
                continue
            big.append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
        if not big or len(big) > 8:
            continue
        if max((b[2] - b[0]) for b in big) < 56:
            continue
        split = "val" if stats["val"] < n_val and (stats["tried"] % 10 == 0) else "train"
        if split == "train" and stats["train"] >= n_train:
            split = "val"
        if split == "val" and stats["val"] >= n_val:
            split = "train"
        img = imread_rgb(p)
        boxes_out = []
        for (x1, y1, x2, y2) in big:
            # skip boxes heavily clipped by image border
            if x1 < 1 or y1 < 1 or x2 > W0 - 1 or y2 > H0 - 1:
                continue
            kpts = kpts_from_head_bbox(x1, y1, x2, y2)
            boxes_out.append((kpts, (x1, y1, x2, y2)))
        if boxes_out and save_sample(split, f"anime_{stats['tried']:05d}", img, boxes_out):
            stats[split] += 1
            stats["inst"] += len(boxes_out)
        stats["tried"] += 1
        if stats["tried"] % 200 == 0:
            log(f"  anime tried={stats['tried']} {stats}")
    log(f"Anime: {stats}")
    return stats


def build_chibi(anime_det, n_val_per_src=6, log=print):
    """Chibi avatar, ZZZ chibi, Touhou portraits (256px). Pseudo-label with anime head detector."""
    srcs = []
    for p in sorted(glob.glob(os.path.join(ROOT, "data/extracted/chibi_avatar/*.png"))):
        srcs.append(("chibi", p))
    for p in sorted(glob.glob(os.path.join(ROOT, "data/raw/zzz_chibi/*.png"))):
        srcs.append(("zzz", p))
    for p in sorted(glob.glob(os.path.join(ROOT, "data/raw/touhou_portraits/train/*.jpg"))):
        srcs.append(("touhou", p))
    for p in sorted(glob.glob(os.path.join(ROOT, "data/raw/touhou_portraits_more/train/*_aug0.jpg"))):
        srcs.append(("touhou2", p))
    random.Random(SEED + 3).shuffle(srcs)
    counters = {}
    stats = {"train": 0, "val": 0, "inst": 0}
    val_count = {}
    prov = {}
    for tag, p in srcs:
        try:
            img = imread_rgb(p)
        except Exception:
            continue
        H, W = img.shape[:2]
        cands = []
        for (x1, y1, x2, y2, c) in det_boxes(anime_det, img, conf=0.35, imgsz=640):
            bw, bh = x2 - x1, y2 - y1
            if bw < 28 or bh < 28 or bw > 0.95 * W or bh > 0.95 * H:
                continue
            if not (0.45 < bw / bh < 2.2):
                continue
            cands.append((c, x1, y1, x2, y2))
        if not cands:
            continue
        # single-character portrait/sticker: keep the highest-confidence head only
        c, x1, y1, x2, y2 = max(cands, key=lambda t: t[0])
        boxes_out = [(kpts_from_head_bbox(x1, y1, x2, y2), (x1, y1, x2, y2))]
        val_count.setdefault(tag, 0)
        split = "val" if val_count[tag] < n_val_per_src else "train"
        if split == "val":
            val_count[tag] += 1
        name = f"{tag}_{counters.get(tag, 0):04d}"
        counters[tag] = counters.get(tag, 0) + 1
        if save_sample(split, name, img, boxes_out):
            stats[split] += 1
            stats["inst"] += len(boxes_out)
            prov[name] = p
    with open(os.path.join(OUT, "chibi_provenance.json"), "w") as f:
        json.dump(prov, f, indent=1)
    log(f"Chibi: {stats} val_count={val_count}")
    return stats


# ---------- GIF-like degraded / sticker variants ----------
def gif_degrade(pil_img, target=160):
    im = pil_img.convert("RGB")
    # random small scale
    w, h = im.size
    s = target / max(w, h)
    im = im.resize((max(16, int(w * s)), max(16, int(h * s))), Image.BILINEAR)
    if random.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))
    if random.random() < 0.3:
        im = ImageEnhance.Contrast(im).enhance(random.uniform(0.85, 1.15))
    # palette quantize with dithering
    colors = random.choice([16, 32, 48, 64, 96, 128])
    q = im.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    out = q.convert("RGB")
    arr = np.array(out).astype(np.float32)
    if random.random() < 0.5:
        arr += np.random.normal(0, random.uniform(2, 8), arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def build_degraded(n=750, n_val=60, log=print):
    """Make low-res GIF-like sticker crops from existing train/val images."""
    rng = random.Random(SEED + 4)
    # gather sources from train split only (to keep val clean, build degraded separately for val from val sources)
    def gather(split):
        items = []
        for lp in glob.glob(os.path.join(OUT, "labels", split, "*.txt")):
            stem = os.path.splitext(os.path.basename(lp))[0]
            if stem.startswith("gif_"):
                continue
            ip = os.path.join(OUT, "images", split, stem + ".jpg")
            if os.path.exists(ip):
                items.append((stem, ip, lp))
        return items

    stats = {"train": 0, "val": 0, "inst": 0}
    prov = {}
    for split, target_n in [("train", n), ("val", n_val)]:
        items = gather(split)
        rng.shuffle(items)
        # prefer anime/chibi for sticker style but mix real
        made = 0
        for stem, ip, lp in items:
            if made >= target_n:
                break
            img = cv2.imread(ip)
            H, W = img.shape[:2]
            rows = [list(map(float, l.split())) for l in open(lp).read().splitlines() if l.strip()]
            if not rows:
                continue
            # center the sticker crop on the largest head box
            r = max(rows, key=lambda rr: rr[3] * rr[4])
            cx, cy, bw, bh = r[1] * W, r[2] * H, r[3] * W, r[4] * H
            if max(bw, bh) < 20:
                continue
            side = max(bw, bh) * rng.uniform(1.5, 2.4)
            side = max(16, min(side, 1.2 * max(W, H)))
            side_i = int(round(side))
            x1i = int(round(cx - side_i / 2)); y1i = int(round(cy - side_i / 2))
            x2i, y2i = x1i + side_i, y1i + side_i
            pad = int(max(0, -x1i, -y1i, x2i - W, y2i - H))
            if pad > 0:
                img2 = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            else:
                img2 = img
            crop = img2[y1i + pad:y2i + pad, x1i + pad:x2i + pad]
            if crop.size == 0:
                continue
            # transform all boxes into crop coords (crop origin = (x1i, y1i) in original coords)
            boxes_out = []
            for rr in rows:
                kx = np.array([[rr[5 + 3 * k] * W, rr[6 + 3 * k] * H] for k in range(3)])
                bx1 = (rr[1] - rr[3] / 2) * W; by1 = (rr[2] - rr[4] / 2) * H
                bx2 = (rr[1] + rr[3] / 2) * W; by2 = (rr[2] + rr[4] / 2) * H
                if not (x1i <= kx[:, 0].mean() <= x2i and y1i <= kx[:, 1].mean() <= y2i):
                    continue
                if (kx[:, 0] < x1i).any() or (kx[:, 0] > x2i).any() or (kx[:, 1] < y1i).any() or (kx[:, 1] > y2i).any():
                    continue
                bx1c, by1c = max(bx1, x1i) - x1i, max(by1, y1i) - y1i
                bx2c, by2c = min(bx2, x2i) - x1i, min(by2, y2i) - y1i
                if bx2c - bx1c < 8 or by2c - by1c < 8:
                    continue
                # require most of the original box to be inside the crop
                inter_area = max(0.0, min(bx2, x2i) - max(bx1, x1i)) * max(0.0, min(by2, y2i) - max(by1, y1i))
                if inter_area < 0.65 * max(1.0, (bx2 - bx1) * (by2 - by1)):
                    continue
                boxes_out.append((kx - np.array([x1i, y1i]), (bx1c, by1c, bx2c, by2c)))
            if not boxes_out:
                continue
            pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            deg = gif_degrade(pil, target=rng.choice([128, 144, 160, 192, 224]))
            deg_bgr = cv2.cvtColor(np.array(deg), cv2.COLOR_RGB2BGR)
            # rescale labels from crop pixel space to the resized degraded image space
            s_resize = deg_bgr.shape[1] / float(side_i)
            boxes_out = [(kp * s_resize, tuple(v * s_resize for v in bb)) for kp, bb in boxes_out]
            if save_sample(split, f"gif_{split}_{made:04d}", deg_bgr, boxes_out):
                made += 1
                stats[split] += 1
                stats["inst"] += len(boxes_out)
                prov[f"gif_{split}_{made - 1:04d}"] = stem
        log(f"  gif-degraded {split}: {made}")
    with open(os.path.join(OUT, "gif_provenance.json"), "w") as f:
        json.dump(prov, f, indent=1)
    log(f"Degraded: {stats}")
    return stats


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    mp, vision, lm = make_landmarker()
    anime_det, human_det = load_detectors()
    stats = {}
    stats["wider"] = build_wider(mp, lm)
    stats["crowd"] = build_crowdhuman(human_det)
    stats["anime"] = build_anime()
    stats["chibi"] = build_chibi(anime_det)
    stats["degraded"] = build_degraded()
    with open(os.path.join(OUT, "build_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print("ALL DONE", round(time.time() - t0, 1), "s", stats)


if __name__ == "__main__":
    main()
