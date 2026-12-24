#!/bin/bash
# Stage-2 group fine-tune launcher
# usage: run_ft.sh <init_ckpt> <epochs> <imgsz> <name> <lr0>
source /home/whu/miniconda3/etc/profile.d/conda.sh
conda activate paddlepaddle
cd /home/whu/disk3/christmas_work/scripts
python train_remote.py \
  --model "$1" \
  --data /home/whu/disk3/christmas_work/extra/data_combined.yaml \
  --epochs "${2:-80}" \
  --imgsz "${3:-640}" \
  --batch 64 \
  --device 1 \
  --name "${4:-yolo26n_pose_ft_group}" \
  --patience 40 \
  --close_mosaic 15 \
  --workers 8 \
  --save_period 10 \
  --optimizer AdamW \
  --lr0 "${5:-0.0005}" \
  --warmup 1.0 \
  --warmup_bias_lr 0.0
