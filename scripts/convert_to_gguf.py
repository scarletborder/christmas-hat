"""Convert a trained Ultralytics YOLO26-pose checkpoint (head + 3 keypoints) into
a pair of GGUF files:

    christmas-head-pose.gguf          <- neck + pose head  (layers 11..23)
    christmas-head-pose-mmproj.gguf   <- backbone / image encoder (layers 0..10)

This is a custom split (llama.cpp does not know this architecture). The split
mirrors the llava/mmproj convention: the "mmproj" file is the visual encoder,
the main file is the task head on top of it. Weights are stored as F32 with
their original PyTorch state-dict names; the model definition (Ultralytics
layer graph YAML) is embedded in the GGUF metadata so that
`christmas_hat.py` can rebuild the exact PoseModel and load both files.

Usage:
    python scripts/convert_to_gguf.py --ckpt models/best.pt --outdir models/gguf
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

import gguf

ARCH = "christmas-head-pose"
SPLIT_LAYER = 11  # layers < SPLIT_LAYER -> mmproj (backbone), >= -> main (neck+head)
PREFIX = "christmas_head_pose."


def _json_default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def extract_state(ckpt_path: str):
    """Return (state_dict float32, yaml dict, names, flip_idx, epoch)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ck.get("ema") or ck.get("model")
    if model is None:
        raise RuntimeError(f"no model found in {ckpt_path}")
    model = model.float().eval()
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    yaml_dict = model.yaml
    names = {int(k): str(v) for k, v in model.names.items()}
    train_args = ck.get("train_args") or {}
    flip_idx = train_args.get("flip_idx") or [1, 0, 2]
    epoch = ck.get("epoch", -1)
    return sd, yaml_dict, names, list(flip_idx), int(epoch)


def layer_index(key: str) -> int | None:
    if not key.startswith("model."):
        return None
    try:
        return int(key.split(".")[1])
    except (IndexError, ValueError):
        return None


def split_state(sd: dict):
    mmproj, main = {}, {}
    for k, v in sd.items():
        li = layer_index(k)
        if li is not None and li < SPLIT_LAYER:
            mmproj[k] = v
        else:
            main[k] = v
    return mmproj, main


def add_common_metadata(w, part: str, yaml_str: str, names: dict, flip_idx, imgsz: int,
                        epoch: int, ckpt_name: str, split_layer: int, end2end: bool):
    w.add_name(f"YOLO26n-pose head/3-kpt ({part})")
    w.add_description(
        "From-scratch YOLO26n-pose for head detection with 3 keypoints "
        "(left_anchor, right_anchor, head_top). Custom GGUF split: "
        "'mmproj' = backbone layers 0..%d, main = neck+head layers %d..23."
        % (split_layer - 1, split_layer)
    )
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    w.add_string(PREFIX + "version", "1")
    w.add_string(PREFIX + "part", part)
    w.add_string(PREFIX + "model_yaml", yaml_str)
    w.add_string(PREFIX + "names", json.dumps({str(k): v for k, v in names.items()}))
    w.add_string(PREFIX + "source_ckpt", ckpt_name)
    w.add_uint32(PREFIX + "split_layer", split_layer)
    w.add_uint32(PREFIX + "imgsz", imgsz)
    w.add_uint32(PREFIX + "nc", len(names))
    w.add_uint32(PREFIX + "epoch", max(epoch, 0))
    w.add_bool(PREFIX + "end2end", bool(end2end))
    w.add_array(PREFIX + "kpt_shape", [3, 3])
    w.add_array(PREFIX + "flip_idx", [int(i) for i in flip_idx])
    w.add_array(PREFIX + "stride", [8, 16, 32])


def add_tensors(w, sd: dict):
    for name in sorted(sd.keys(), key=_tensor_sort_key):
        t = sd[name]
        if t.dtype == torch.int64 or (t.dim() == 0 and t.dtype in (torch.int64, torch.int32)):
            # BatchNorm num_batches_tracked -> int64 scalar
            arr = t.detach().cpu().numpy().astype(np.int64)
        else:
            arr = t.detach().cpu().numpy().astype(np.float32)
        arr = np.ascontiguousarray(arr)
        w.add_tensor(name, arr)


def _tensor_sort_key(name: str):
    parts = name.split(".")
    out = []
    for p in parts:
        out.append((0, int(p)) if p.isdigit() else (1, p))
    return out


def write_gguf(path: str, arch: str, part: str, sd: dict, yaml_str: str, names: dict,
               flip_idx, imgsz: int, epoch: int, ckpt_name: str, end2end: bool):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    w = gguf.GGUFWriter(path, arch)
    add_common_metadata(w, part, yaml_str, names, flip_idx, imgsz, epoch, ckpt_name,
                        SPLIT_LAYER, end2end)
    add_tensors(w, sd)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/best.pt")
    ap.add_argument("--outdir", default="models/gguf")
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--name", default="christmas-head-pose")
    ap.add_argument("--verify", action="store_true", help="reload and compare with original")
    ap.add_argument("--verify-image", default="example/1280px-デジウィ_STiLL封面.png")
    args = ap.parse_args()

    sd, yaml_dict, names, flip_idx, epoch = extract_state(args.ckpt)
    yaml_str = json.dumps(yaml_dict, default=_json_default)
    mmproj_sd, main_sd = split_state(sd)
    n_params = sum(int(v.numel()) for v in sd.values())
    n_mm = sum(int(v.numel()) for v in mmproj_sd.values())
    n_main = sum(int(v.numel()) for v in main_sd.values())
    print(f"checkpoint: {args.ckpt}  epoch={epoch}  tensors={len(sd)}  params={n_params:,}")
    print(f"  mmproj (backbone layers 0..{SPLIT_LAYER - 1}): {len(mmproj_sd)} tensors, {n_mm:,} params")
    print(f"  main   (neck+head layers {SPLIT_LAYER}..): {len(main_sd)} tensors, {n_main:,} params")

    main_path = os.path.join(args.outdir, f"{args.name}.gguf")
    mm_path = os.path.join(args.outdir, f"{args.name}-mmproj.gguf")
    ckpt_name = os.path.basename(args.ckpt)
    # The saved EMA head runs with end2end=False (one2many branch + NMS); this is
    # what YOLO.predict uses for this checkpoint, so record it for the runtime.
    end2end = False
    write_gguf(mm_path, ARCH, "mmproj", mmproj_sd, yaml_str, names, flip_idx, args.imgsz,
               epoch, ckpt_name, end2end)
    write_gguf(main_path, ARCH, "main", main_sd, yaml_str, names, flip_idx, args.imgsz,
               epoch, ckpt_name, end2end)
    for p in (mm_path, main_path):
        print(f"wrote {p}  ({os.path.getsize(p) / 1e6:.2f} MB)")

    if args.verify:
        verify(main_path, mm_path, sd, yaml_str, names, args.imgsz, args.verify_image)


# ----------------------------------------------------------------------------
# Read-back helpers (also imported by christmas_hat.py)
# ----------------------------------------------------------------------------
def read_gguf_kv(path: str) -> dict:
    reader = gguf.GGUFReader(path)
    kv = {}
    for name, field in reader.fields.items():
        if name.startswith("GGUF."):
            continue
        kv[name] = field_value(field)
    return kv, reader


def field_value(field):
    return field.contents()


def read_gguf_state(path: str):
    """Return (state_dict {name: torch.Tensor}, kv dict)."""
    kv, reader = read_gguf_kv(path)
    sd = {}
    for t in reader.tensors:
        arr = np.array(t.data)  # numpy view of stored data (F32 / I64)
        sd[t.name] = torch.from_numpy(arr.copy())
    return sd, kv


def load_split_gguf(main_path: str, mmproj_path: str):
    """Load both GGUF files and merge into one state dict + metadata."""
    main_sd, kv_main = read_gguf_state(main_path)
    mm_sd, kv_mm = read_gguf_state(mmproj_path)
    sd = {}
    sd.update(mm_sd)
    sd.update(main_sd)
    kv = dict(kv_mm)
    kv.update(kv_main)
    return sd, kv


def verify(main_path, mm_path, orig_sd, yaml_str, names, imgsz, image_path):
    from ultralytics.nn.tasks import PoseModel

    sd, kv = load_split_gguf(main_path, mm_path)
    missing = [k for k in orig_sd if k not in sd]
    extra = [k for k in sd if k not in orig_sd]
    assert not missing and not extra, (missing[:5], extra[:5])
    max_diff = 0.0
    for k, v in orig_sd.items():
        d = (sd[k].float() - v.float()).abs().max().item()
        max_diff = max(max_diff, d)
    print(f"verify: {len(sd)} tensors round-tripped, max |diff| = {max_diff:.3e}")
    assert max_diff == 0.0, "tensor mismatch after GGUF round trip"

    model = PoseModel(json.loads(kv[PREFIX + "model_yaml"]), ch=3, nc=len(names),
                      data_kpt_shape=(3, 3))
    model.load_state_dict(sd, strict=True)
    model.float().eval()

    # compare inference against original checkpoint
    orig_model = PoseModel(json.loads(yaml_str), ch=3, nc=len(names), data_kpt_shape=(3, 3))
    orig_model.load_state_dict(orig_sd, strict=True)
    orig_model.float().eval()

    import cv2
    img = cv2.imread(image_path)
    if img is None:
        print("verify: image not found, skipping inference check:", image_path)
        return
    H, W = img.shape[:2]
    r = min(imgsz / H, imgsz / W)
    nw, nh = int(round(W * r)), int(round(H * r))
    dw, dh = (imgsz - nw) / 2, (imgsz - nh) / 2
    im = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    x = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))).float()[None] / 255.0
    with torch.no_grad():
        y1 = orig_model(x)
        y2 = model(x)
    y1 = y1[0] if isinstance(y1, (tuple, list)) else y1
    y2 = y2[0] if isinstance(y2, (tuple, list)) else y2
    d = (y1 - y2).abs().max().item()
    print(f"verify: inference max |diff| = {d:.3e}  (shape {tuple(y2.shape)})")
    assert d < 1e-4, "inference mismatch"


if __name__ == "__main__":
    main()
