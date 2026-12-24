"""Stage-2 extra data for group-photo / small-head fine-tuning.

Outputs:
  data/extra/head_pose_extra/images/train/*.jpg + labels/train/*.txt   (extra train pool)
      wx_*  : WIDER faces from the unused shuffled pool (multi-face biased, MediaPipe labels)
      cx_*  : CrowdHuman Val split (wesjos head detector -> geometric keypoints)
      gs_*  : synthetic group composites built from existing train crops
  data/extra/group_eval/images/*.jpg + labels/*.txt                    (held-out group eval)
      gw_*  : WIDER unused-pool images with >=3 labeled heads
      gs_eval_* : synthetic group composites built from existing val crops

Usage: python scripts/build_extra_group.py [wider|crowd|synth|all]
"""
import glob
import json
import os
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_dataset as bd
from label_utils import bbox_from_kpts

ROOT = bd.ROOT
EXTRA = os.path.join(ROOT, "data", "extra", "head_pose_extra")
GEVAL = os.path.join(ROOT, "data", "extra", "group_eval")
STATS = os.path.join(ROOT, "data", "extra", "extra_stats.json")


def save_stats(upd):
    s = json.load(open(STATS)) if os.path.exists(STATS) else {}
    s.update(upd)
    json.dump(s, open(STATS, "w"), indent=1)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save_to(out_dir, split, name, img, boxes):
    """boxes: list of (kpts 3x2 px, bbox x1,y1,x2,y2 px). split='' -> images/ labels/ directly."""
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
    d_img = os.path.join(out_dir, "images", split) if split else os.path.join(out_dir, "images")
    d_lbl = os.path.join(out_dir, "labels", split) if split else os.path.join(out_dir, "labels")
    os.makedirs(d_img, exist_ok=True)
    os.makedirs(d_lbl, exist_ok=True)
    cv2.imwrite(os.path.join(d_img, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(os.path.join(d_lbl, name + ".txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return True


def wider_label_image(mp, lm, img, boxes, max_boxes=40):
    out = []
    for b in boxes[:max_boxes]:
        x, y, w, h = b[:4]
        if w < 24 or h < 24 or b[9] == 1:
            continue
        r = bd.mp_detect_box(mp, lm, img, b)
        if r is None:
            continue
        kpts, chin, bbox = r
        if np.linalg.norm(kpts[1] - kpts[0]) < 14:
            continue
        out.append((kpts, bbox))
    return out


def build_wider():
    stats_path = STATS
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}
    ann = bd.parse_wider()
    names = sorted(ann.keys())
    random.Random(bd.SEED).shuffle(names)
    used = json.load(open(os.path.join(ROOT, "data/head_pose/build_stats.json")))["wider"]["tried"]
    pool = names[used:]
    pool_set = set(pool)

    # deterministic candidate ordering: group_eval first (>=3 boxes), then multi, then single
    rng = random.Random(bd.SEED + 101)
    multi = [n for n in pool if sum(1 for b in ann[n] if b[2] >= 24 and b[3] >= 24 and b[9] != 1) >= 2]
    single = [n for n in pool if sum(1 for b in ann[n] if b[2] >= 24 and b[3] >= 24 and b[9] != 1) == 1]
    rng.shuffle(multi)
    rng.shuffle(single)
    log(f"pool={len(pool)} multi={len(multi)} single={len(single)}")

    mp, vision, lm = bd.make_landmarker()
    t0 = time.time()
    done_names = set()

    # ---- group_eval: images with >=3 valid labeled heads ----
    ge = stats.get("group_eval", {"wider": 0, "inst": 0, "tried": 0})
    ge_need = 110
    if ge["wider"] < ge_need:
        for n in multi:
            if ge["wider"] >= ge_need:
                break
            if sum(1 for b in ann[n] if b[2] >= 24 and b[3] >= 24 and b[9] != 1) < 3:
                continue
            img = bd.imread_rgb(os.path.join(ROOT, "data/extracted/wider/WIDER_train/images", n))
            ge["tried"] += 1
            out = wider_label_image(mp, lm, img, ann[n])
            if len(out) >= 3:
                if save_to(GEVAL, "", f"gw_{ge['wider']:04d}", img, out):
                    ge["wider"] += 1
                    ge["inst"] += len(out)
                    done_names.add(n)
            if ge["tried"] % 25 == 0:
                log(f"  group_eval tried={ge['tried']} got={ge['wider']} inst={ge['inst']} {time.time()-t0:.0f}s")
    stats["group_eval"] = ge
    log("group_eval:", ge)

    # ---- wider_extra train: multi-face first, then some single-face ----
    we = stats.get("wider_extra", {"multi": 0, "single": 0, "inst": 0, "tried": 0})
    need_multi, need_single = 1100, 350
    if we["multi"] < need_multi or we["single"] < need_single:
        for n in multi + single:
            if we["multi"] >= need_multi and we["single"] >= need_single:
                break
            if n in done_names:
                continue
            nb = sum(1 for b in ann[n] if b[2] >= 24 and b[3] >= 24 and b[9] != 1)
            if nb >= 2 and we["multi"] >= need_multi:
                continue
            if nb < 2 and we["single"] >= need_single:
                continue
            img = bd.imread_rgb(os.path.join(ROOT, "data/extracted/wider/WIDER_train/images", n))
            we["tried"] += 1
            out = wider_label_image(mp, lm, img, ann[n])
            if not out:
                continue
            name = f"wx_{we['multi'] + we['single']:05d}"
            if save_to(EXTRA, "train", name, img, out):
                if nb >= 2:
                    we["multi"] += 1
                else:
                    we["single"] += 1
                we["inst"] += len(out)
                done_names.add(n)
            if we["tried"] % 50 == 0:
                log(f"  wider_extra tried={we['tried']} {we} {time.time()-t0:.0f}s")
    stats["wider_extra"] = we
    log("wider_extra:", we)
    save_stats(stats)


def parse_wider_ann(fn):
    lines = open(fn).read().splitlines()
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


def build_wider_val():
    stats = json.load(open(STATS)) if os.path.exists(STATS) else {}
    ann = parse_wider_ann(os.path.join(ROOT, "data/extracted/wider_split/wider_face_split/wider_face_val_bbx_gt.txt"))
    img_root = os.path.join(ROOT, "data/extracted/wider_val/WIDER_val/images")
    pool = sorted(ann.keys())
    rng = random.Random(bd.SEED + 301)
    multi = [n for n in pool if sum(1 for b in ann[n] if b[2] >= 24 and b[3] >= 24 and b[9] != 1) >= 2]
    single = [n for n in pool if sum(1 for b in ann[n] if b[2] >= 24 and b[3] >= 24 and b[9] != 1) == 1]
    rng.shuffle(multi)
    rng.shuffle(single)
    log(f"wider_val pool={len(pool)} multi={len(multi)} single={len(single)}")

    mp, vision, lm = bd.make_landmarker()
    t0 = time.time()
    done_names = set()

    ge = stats.get("group_eval_wval", {"imgs": 0, "inst": 0, "tried": 0})
    ge_need = 100
    if ge["imgs"] < ge_need:
        for n in multi:
            if ge["imgs"] >= ge_need:
                break
            if sum(1 for b in ann[n] if b[2] >= 24 and b[3] >= 24 and b[9] != 1) < 3:
                continue
            img = bd.imread_rgb(os.path.join(img_root, n))
            ge["tried"] += 1
            out = wider_label_image(mp, lm, img, ann[n])
            if len(out) >= 3:
                if save_to(GEVAL, "", f"gv_{ge['imgs']:04d}", img, out):
                    ge["imgs"] += 1
                    ge["inst"] += len(out)
                    done_names.add(n)
            if ge["tried"] % 50 == 0:
                log(f"  group_eval_wval tried={ge['tried']} {ge} {time.time()-t0:.0f}s")
    stats["group_eval_wval"] = ge
    log("group_eval_wval:", ge)

    we = stats.get("wider_val_extra", {"multi": 0, "single": 0, "inst": 0, "tried": 0})
    need_multi, need_single = 1400, 300
    if we["multi"] < need_multi or we["single"] < need_single:
        for n in multi + single:
            if we["multi"] >= need_multi and we["single"] >= need_single:
                break
            if n in done_names:
                continue
            nb = sum(1 for b in ann[n] if b[2] >= 24 and b[3] >= 24 and b[9] != 1)
            if nb >= 2 and we["multi"] >= need_multi:
                continue
            if nb < 2 and we["single"] >= need_single:
                continue
            img = bd.imread_rgb(os.path.join(img_root, n))
            we["tried"] += 1
            out = wider_label_image(mp, lm, img, ann[n])
            if not out:
                continue
            name = f"wv_{we['multi'] + we['single']:05d}"
            if save_to(EXTRA, "train", name, img, out):
                if nb >= 2:
                    we["multi"] += 1
                else:
                    we["single"] += 1
                we["inst"] += len(out)
                done_names.add(n)
            if we["tried"] % 50 == 0:
                log(f"  wider_val_extra tried={we['tried']} {we} {time.time()-t0:.0f}s")
    stats["wider_val_extra"] = we
    log("wider_val_extra:", we)
    save_stats(stats)


def build_crowd():
    stats = json.load(open(STATS)) if os.path.exists(STATS) else {}
    files = sorted(glob.glob(os.path.join(ROOT, "data/raw/crowdhuman_val/Val/*")))
    if not files:
        files = sorted(glob.glob(os.path.join(ROOT, "data/raw/crowdhuman_val/**/*"), recursive=True))
        files = [f for f in files if os.path.isfile(f) and os.path.splitext(f)[1].lower() in (".jpg", ".png", ".jpeg")]
    log("crowdhuman extra files:", len(files))
    if not files:
        return
    anime, human = bd.load_detectors()
    cs = stats.get("crowd_extra", {"imgs": 0, "inst": 0})
    for i, p in enumerate(files):
        try:
            img = bd.imread_rgb(p)
        except Exception:
            continue
        H, W = img.shape[:2]
        out = []
        for (x1, y1, x2, y2, c) in bd.det_boxes(human, img, conf=0.35, imgsz=640):
            bw, bh = x2 - x1, y2 - y1
            if bw < 20 or bh < 20:
                continue
            if not (0.45 < bw / bh < 2.2):
                continue
            if bw > 0.9 * W or bh > 0.9 * H:
                continue
            kpts = bd.kpts_from_head_bbox(x1, y1, x2, y2)
            out.append((kpts, (x1 - 0.04 * bw, y1 - 0.04 * bh, x2 + 0.04 * bw, y2 + 0.04 * bh)))
        if out and save_to(EXTRA, "train", f"cx_{i:04d}", img, out):
            cs["imgs"] += 1
            cs["inst"] += len(out)
        if (i + 1) % 25 == 0:
            log(f"  crowd {i+1}/{len(files)} {cs}")
    stats["crowd_extra"] = cs
    log("crowd_extra:", cs)
    save_stats(stats)


def build_anime_extra():
    """Multi-head anime group images from the unused deepghs pool (bbox labels -> geometric kpts)."""
    stats = json.load(open(STATS)) if os.path.exists(STATS) else {}
    img_dir = os.path.join(ROOT, "data/extracted/anime_head/train/images")
    lbl_dir = os.path.join(ROOT, "data/extracted/anime_head/train/labels")
    imgs = sorted(glob.glob(os.path.join(img_dir, "*")))
    random.Random(bd.SEED + 2).shuffle(imgs)
    tried0 = json.load(open(os.path.join(ROOT, "data/head_pose/build_stats.json")))["anime"]["tried"]
    pool = imgs[tried0:]
    ae = stats.get("anime_extra", {"train": 0, "inst": 0, "tried": 0})
    ge = stats.get("group_eval_anime", {"imgs": 0, "inst": 0, "tried": 0})
    need_eval, need_train = 80, 900
    log(f"anime pool={len(pool)}")

    def candidates(p):
        stem = os.path.splitext(os.path.basename(p))[0]
        lp = os.path.join(lbl_dir, stem + ".txt")
        if not os.path.exists(lp):
            return None
        rows = [list(map(float, l.split())) for l in open(lp).read().splitlines() if l.strip()]
        if not rows:
            return None
        try:
            im = Image.open(p)
            W0, H0 = im.size
        except Exception:
            return None
        if min(W0, H0) < 200:
            return None
        big = []
        for r in rows:
            cx, cy, bw, bh = r[1] * W0, r[2] * H0, r[3] * W0, r[4] * H0
            if bw < 28 or bh < 28:
                continue
            if bw > 0.92 * W0 or bh > 0.92 * H0:
                continue
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
            if x1 < 1 or y1 < 1 or x2 > W0 - 1 or y2 > H0 - 1:
                continue
            big.append((x1, y1, x2, y2))
        if not (2 <= len(big) <= 12):
            return None
        if max((b[2] - b[0]) for b in big) < 48:
            return None
        return im, W0, H0, big

    t0 = time.time()
    done = set()
    # pass 1: group eval (>=3 heads)
    if ge["imgs"] < need_eval:
        for p in pool:
            if ge["imgs"] >= need_eval:
                break
            c = candidates(p)
            if c is None:
                continue
            im, W0, H0, big = c
            if len(big) < 3:
                continue
            ge["tried"] += 1
            try:
                if bd.nsfw_score(im) > 0.5:
                    continue
            except Exception as e:
                log("nsfw err", e)
            img = bd.imread_rgb(p)
            out = [(bd.kpts_from_head_bbox(*b), b) for b in big]
            if save_to(GEVAL, "", f"ga_{ge['imgs']:04d}", img, out):
                ge["imgs"] += 1
                ge["inst"] += len(out)
                done.add(p)
            if ge["tried"] % 20 == 0:
                log(f"  group_eval_anime tried={ge['tried']} {ge} {time.time()-t0:.0f}s")
    stats["group_eval_anime"] = ge
    log("group_eval_anime:", ge)

    # pass 2: train extras (multi-head first, then 2-head)
    if ae["train"] < need_train:
        for min_heads in (3, 2):
            for p in pool:
                if ae["train"] >= need_train:
                    break
                if p in done:
                    continue
                c = candidates(p)
                if c is None:
                    continue
                im, W0, H0, big = c
                if len(big) < min_heads:
                    continue
                if min_heads == 2 and len(big) >= 3:
                    continue
                ae["tried"] += 1
                try:
                    if bd.nsfw_score(im) > 0.5:
                        continue
                except Exception:
                    pass
                img = bd.imread_rgb(p)
                out = [(bd.kpts_from_head_bbox(*b), b) for b in big]
                if save_to(EXTRA, "train", f"ax_{ae['train']:05d}", img, out):
                    ae["train"] += 1
                    ae["inst"] += len(out)
                    done.add(p)
                if ae["tried"] % 50 == 0:
                    log(f"  anime_extra tried={ae['tried']} {ae} {time.time()-t0:.0f}s")
            if ae["train"] >= need_train:
                break
    stats["anime_extra"] = ae
    log("anime_extra:", ae)
    save_stats(stats)


# ---------------- synthetic group composites ----------------
def load_pose_label(lp, W, H):
    rows = []
    for l in open(lp):
        p = l.split()
        if not p:
            continue
        cx, cy, bw, bh = map(float, p[1:5])
        cx, cy, bw, bh = cx * W, cy * H, bw * W, bh * H
        kp = np.array([[float(p[5]), float(p[6])], [float(p[8]), float(p[9])], [float(p[11]), float(p[12])]])
        kp = kp * [W, H]
        rows.append((np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]), kp))
    return rows


def load_sources(split):
    src = []
    ip = os.path.join(ROOT, "data/head_pose/images", split)
    lp = os.path.join(ROOT, "data/head_pose/labels", split)
    for p in sorted(glob.glob(os.path.join(ip, "*"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        l = os.path.join(lp, stem + ".txt")
        if not os.path.exists(l):
            continue
        img = bd.imread_rgb(p)
        H, W = img.shape[:2]
        rows = load_pose_label(l, W, H)
        rows = [r for r in rows if np.linalg.norm(r[1][1] - r[1][0]) >= 14]
        if rows:
            src.append((img, rows))
    return src


def paste_patch(canvas, patch, px, py):
    ph, pw = patch.shape[:2]
    H, W = canvas.shape[:2]
    f = max(2, int(0.06 * min(pw, ph)))
    m = np.ones((ph, pw), np.float32)
    ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
    m[:f, :] *= ramp[:, None]
    m[-f:, :] *= ramp[::-1][:, None]
    m[:, :f] *= ramp[None, :]
    m[:, -f:] *= ramp[::-1][None, :]
    m = m[:, :, None]
    roi = canvas[py:py + ph, px:px + pw].astype(np.float32)
    canvas[py:py + ph, px:px + pw] = (roi * (1 - m) + patch.astype(np.float32) * m).astype(np.uint8)


def make_composite(rng, sources, canvas_sizes):
    W, H = rng.choice(canvas_sizes)
    c1 = np.array([rng.randint(205, 255) for _ in range(3)], np.float32)
    c2 = np.array([rng.randint(150, 245) for _ in range(3)], np.float32)
    t = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]
    canvas = (c1 * (1 - t) + c2 * t) * np.ones((H, W, 1), np.float32)
    nrs = np.random.RandomState(rng.randrange(1 << 30))
    canvas += nrs.normal(0, 4, canvas.shape).astype(np.float32)
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    K = rng.randint(3, 8)
    out = []
    for _ in range(K * 3):
        if len(out) >= K:
            break
        img, rows = sources[rng.randrange(len(sources))]
        H0, W0 = img.shape[:2]
        bi = rng.randrange(len(rows))
        bb, kp = rows[bi]
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        if bw < 12 or bh < 12:
            continue
        side = int(max(bw, bh) * rng.uniform(1.3, 1.9))
        side = max(side, 24)
        cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        x1c = int(round(cx - side / 2 + rng.uniform(-0.1, 0.1) * side))
        y1c = int(round(cy - side / 2 + rng.uniform(-0.1, 0.1) * side))
        # padded crop
        pl, pt = max(0, -x1c), max(0, -y1c)
        pr, pb = max(0, x1c + side - W0), max(0, y1c + side - H0)
        pimg = cv2.copyMakeBorder(img, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
        x1p, y1p = x1c + pl, y1c + pt
        crop = pimg[y1p:y1p + side, x1p:x1p + side]
        if crop.shape[0] != side or crop.shape[1] != side:
            continue
        # instances in crop coords
        inst = []
        for b2, k2 in rows:
            kc = k2 - [x1c, y1c]
            bc = b2 - [x1c, y1c, x1c, y1c]
            if (kc[:, 0] > 1).all() and (kc[:, 0] < side - 2).all() and (kc[:, 1] > 1).all() and (kc[:, 1] < side - 2).all():
                inst.append((bc, kc))
        if not inst:
            continue
        # rotate
        ang = rng.uniform(-24, 24)
        if rng.random() < 0.12:
            ang = rng.choice([-1, 1]) * rng.uniform(28, 40)
        M = cv2.getRotationMatrix2D((side / 2, side / 2), ang, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw = int(np.ceil(side * cos + side * sin))
        nh = int(np.ceil(side * sin + side * cos))
        M[0, 2] += nw / 2 - side / 2
        M[1, 2] += nh / 2 - side / 2
        rot = cv2.warpAffine(crop, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inst_r = []
        for bc, kc in inst:
            kr = kc @ M[:, :2].T + M[:, 2]
            x1r, y1r, x2r, y2r = bc[0], bc[1], bc[2], bc[3]
            corners = np.array([[x1r, y1r, 1], [x2r, y1r, 1], [x2r, y2r, 1], [x1r, y2r, 1]])
            cr = corners @ M.T
            if (kr[:, 0] > 1).all() and (kr[:, 0] < nw - 2).all() and (kr[:, 1] > 1).all() and (kr[:, 1] < nh - 2).all():
                inst_r.append((cr, kr))
        if not inst_r:
            continue
        # scale: target anchor width log-uniform [22, 90] px
        cr_sel, kr_sel = inst_r[0]
        w_rot = float(np.linalg.norm(kr_sel[1] - kr_sel[0]))
        if w_rot < 3:
            continue
        tgt = float(np.exp(rng.uniform(np.log(22.0), np.log(90.0))))
        s = tgt / w_rot
        rw, rh = int(round(nw * s)), int(round(nh * s))
        if rw > W or rh > H or rw < 8 or rh < 8:
            continue
        patch = cv2.resize(rot, (rw, rh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        sx, sy = rw / nw, rh / nh
        px = rng.randint(0, W - rw)
        py = rng.randint(0, H - rh)
        paste_patch(canvas, patch, px, py)
        for cr, kr in inst_r:
            kn = kr * [sx, sy] + [px, py]
            if not ((kn[:, 0] >= 0).all() and (kn[:, 0] <= W - 1).all() and (kn[:, 1] >= 0).all() and (kn[:, 1] <= H - 1).all()):
                continue
            cn = cr * [sx, sy] + [px, py]
            bx = (max(0.0, cn[:, 0].min()), max(0.0, cn[:, 1].min()), min(float(W), cn[:, 0].max()), min(float(H), cn[:, 1].max()))
            if bx[2] - bx[0] < 6 or bx[3] - bx[1] < 6:
                continue
            if np.linalg.norm(kn[1] - kn[0]) < 12:
                continue
            out.append((kn, bx))
    return canvas, out


def build_synth():
    stats = json.load(open(STATS)) if os.path.exists(STATS) else {}
    ss = stats.get("synth", {"train": 0, "eval": 0, "inst_train": 0, "inst_eval": 0})
    canvas_sizes = [(640, 480), (800, 600), (960, 640), (640, 640), (960, 720), (1280, 720)]
    if ss["train"] < 650:
        src = load_sources("train")
        log("synth train sources:", len(src))
        rng = random.Random(bd.SEED + 201)
        t0 = time.time()
        i = ss["train"]
        while ss["train"] < 650:
            img, out = make_composite(rng, src, canvas_sizes)
            if len(out) < 2:
                continue
            if save_to(EXTRA, "train", f"gs_{i:05d}", img, out):
                ss["train"] += 1
                ss["inst_train"] += len(out)
                i += 1
            if ss["train"] % 50 == 0:
                log(f"  synth train {ss} {time.time()-t0:.0f}s")
    if ss["eval"] < 70:
        src = load_sources("val")
        log("synth eval sources:", len(src))
        rng = random.Random(bd.SEED + 202)
        t0 = time.time()
        i = ss["eval"]
        while ss["eval"] < 70:
            img, out = make_composite(rng, src, canvas_sizes)
            if len(out) < 2:
                continue
            if save_to(GEVAL, "", f"gs_eval_{i:04d}", img, out):
                ss["eval"] += 1
                ss["inst_eval"] += len(out)
                i += 1
            if ss["eval"] % 20 == 0:
                log(f"  synth eval {ss} {time.time()-t0:.0f}s")
    stats["synth"] = ss
    log("synth:", ss)
    save_stats(stats)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("wider", "all"):
        build_wider()
    if what in ("wider_val", "all"):
        build_wider_val()
    if what in ("crowd", "all"):
        build_crowd()
    if what in ("synth", "all"):
        build_synth()
    if what in ("anime", "all"):
        build_anime_extra()
