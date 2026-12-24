"""Train YOLO26n-pose from scratch on the head 3-keypoint dataset (remote GPU 1)."""
import argparse
import os
import sys

os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
from ultralytics import YOLO


def patch_fp32_checkpoints():
    """Keep saved checkpoints in FP32 instead of ultralytics' default FP16.

    save_model() serializes the EMA as `deepcopy(ema).half()` and
    strip_optimizer() casts to FP16 as well. In this run a few neck-layer BN
    `running_var` buffers grow beyond the FP16 max (65504) and get clamped
    (nan_to_num), which corrupts eval-mode inference of the reloaded checkpoint
    (training-time FP32 validation is unaffected). Patching nn.Module.half to a
    no-op around those two functions keeps checkpoints in FP32.
    """
    import torch.nn as nn
    import ultralytics.engine.trainer as ut
    from ultralytics.utils import torch_utils

    if getattr(ut.BaseTrainer, "_fp32_patch", False):
        return

    def _with_no_half(fn):
        def wrapper(*args, **kwargs):
            orig = nn.Module.half
            nn.Module.half = lambda self, *a, **k: self
            try:
                return fn(*args, **kwargs)
            finally:
                nn.Module.half = orig
        return wrapper

    ut.BaseTrainer.save_model = _with_no_half(ut.BaseTrainer.save_model)
    ut.strip_optimizer = _with_no_half(ut.strip_optimizer)
    torch_utils.strip_optimizer = _with_no_half(torch_utils.strip_optimizer)
    ut.BaseTrainer._fp32_patch = True


def build_augmentations():
    """GIF-like degradations (motion blur, downscale, compression, noise, posterize)."""
    return [
        A.MotionBlur(blur_limit=(3, 7), p=0.12),
        A.Downscale(scale_range=(0.3, 0.8), p=0.12),
        A.ImageCompression(quality_range=(25, 80), p=0.25),
        A.GaussNoise(std_range=(0.02, 0.10), p=0.15),
        A.Posterize(num_bits=(4, 6), p=0.12),
        A.ToGray(p=0.05),
        A.CLAHE(p=0.05),
        A.RandomBrightnessContrast(p=0.2),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/whu/disk3/christmas_work/head_pose/data.yaml")
    ap.add_argument("--model", default="yolo26n-pose.yaml")
    ap.add_argument("--epochs", type=int, default=350)
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="yolo26n_pose_scratch")
    ap.add_argument("--project", default="/home/whu/disk3/christmas_work/runs")
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--close_mosaic", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cache", default="false")
    ap.add_argument("--save_period", type=int, default=25)
    ap.add_argument("--optimizer", default="auto")
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--warmup", type=float, default=3.0)
    ap.add_argument("--warmup_bias_lr", type=float, default=0.0)
    ap.add_argument("--freeze", type=int, default=None)
    ap.add_argument("--mosaic", type=float, default=1.0)
    a = ap.parse_args()
    patch_fp32_checkpoints()

    if a.resume:
        ckpt = os.path.join(a.project, a.name, "weights", "last.pt")
        model = YOLO(ckpt)
        model.train(resume=True)
        return

    model = YOLO(a.model)
    kwargs = dict(
        data=a.data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        workers=a.workers,
        project=a.project,
        name=a.name,
        exist_ok=True,
        # YOLO.train(): weights = None if pretrained is False else self.model.
        # Must be True when --model is a .pt checkpoint, otherwise the trainer
        # re-initialises from the yaml and silently trains from scratch.
        pretrained=(not str(a.model).endswith(".yaml")),
        optimizer=a.optimizer,
        cos_lr=True,
        warmup_epochs=a.warmup,
        # ultralytics default is 0.1; only auto sets 0.0. 0.1 wrecks a converged model during fine-tuning.
        warmup_bias_lr=a.warmup_bias_lr,
        patience=a.patience,
        seed=0,
        deterministic=False,
        # geometry (rotation is essential for tilted / upside-down heads)
        degrees=40.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.0,
        mosaic=a.mosaic,
        close_mosaic=a.close_mosaic,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        # color
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        erasing=0.3,
        # GIF-like degradation via Albumentations
        augmentations=build_augmentations(),
        plots=True,
        val=True,
        save_period=a.save_period,
        cache=(a.cache.lower() == "true"),
        verbose=True,
    )
    if a.lr0 is not None:
        if a.optimizer == "auto":
            kwargs["optimizer"] = "AdamW"
        kwargs["lr0"] = a.lr0
    if a.freeze is not None:
        kwargs["freeze"] = a.freeze
    model.train(**kwargs)


if __name__ == "__main__":
    main()
