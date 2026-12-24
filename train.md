# 训练与导出 GGUF

本文档记录 Christmas Hat 模型（从零训练的 **YOLO26n-pose**，1 类 `head` + 3 个关键点）的数据构建、训练、微调与 GGUF 导出流程。

返回使用说明：[README.md](README.md)

## 相关脚本

```
scripts/
  download_data.py          从 HuggingFace 下载原始数据集到 data/raw
  label_utils.py            伪标签几何工具（MediaPipe 人脸椭圆 -> 3 关键点；bbox -> 3 关键点）
  build_dataset.py          构建 data/head_pose（YOLO pose 格式，train 3509 / val 346 张）
  build_extra_group.py      构建群像/小头补充数据 data/extra（WIDER 剩余池 + WIDER val + CrowdHuman val + 二次元群像 + 合成群像）
  convert_to_gguf.py        将 best.pt 拆分为 main GGUF + mmproj GGUF（并回读校验）
remote/
  train_remote.py           远端训练脚本（Albumentations GIF 退化增强、cos_lr、mosaic、FP32 checkpoint 修复等）
  run_ft.sh                 群像微调启动脚本
  data.yaml                 数据集配置（flip_idx: [1, 0, 2]）
tools/
  remote_exec.py            SSH/SFTP 远端执行辅助脚本（REMOTE_PASS 环境变量提供密码）
```

## 数据集（3509 train / 346 val，11049 / 1169 个实例）

| 来源 | 说明 | 标签方式 |
|------|------|----------|
| 真人 ~40% | WIDER FACE（1000+100 张，3578 实例） | MediaPipe Face Landmarker 人脸椭圆 -> 倾斜感知 3 点 |
| 真人补充 | CrowdHuman 子集（84+12 张，头盔/背影/遮挡，1056 实例） | 人头检测器 bbox -> 几何 3 点 |
| 二次元 ~45% | `deepghs/anime_head_detection`（1450+150 张，6442 实例，NSFW 过滤） | 头部 bbox -> 几何 3 点 |
| Q 版/头像 | kawaii_chibi_avatar / touhou_portraits / zenlesszonezero_chibi（225+24 张） | anime head detector 取最高置信框 -> 几何 3 点 |
| GIF 退化 ~15% | 从以上来源裁切，缩放到 128~224px + 模糊 + 调色板量化抖动 + 噪点（750+60 张） | 标签随变换同步缩放 |

> 尝试过用本地 Qwen2.5-VL-7B 给二次元打点，但单张 6~22s 且坐标不可靠（head_top 常与锚点重合），
> 最终二次元/Q 版统一使用检测框几何打点（无法体现歪头角度，靠 `degrees=40` 旋转增强弥补）。

## 训练

远端 `root@10.201.167.123`（2× RTX A6000，GPU 1），conda 环境 `paddlepaddle`：

```bash
nohup python train_remote.py --epochs 350 --name yolo26n_pose_scratch \
  --patience 60 --close_mosaic 20 --workers 8 > train.log 2>&1 &
```

- 模型：`yolo26n-pose.yaml`，`pretrained=False`（从零），nc=1，kpt_shape=[3,3]，2.7M 参数
- `imgsz=480`、`batch=64`、`optimizer=auto`、`cos_lr=True`、`warmup_epochs=3`、`patience=60`
- 增强：`degrees=40`、`scale=0.5`、`mosaic=1.0`、`close_mosaic=20`、`fliplr=0.5`
  + Albumentations：MotionBlur / Downscale / ImageCompression / GaussNoise / Posterize / ToGray / CLAHE / RandomBrightnessContrast
- 取 `best.pt`

### 结果（`yolo26n_pose_fp32`，350 epoch，0.83 小时，记为 m350）

| | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box | 0.859 | 0.756 | 0.847 | 0.538 |
| Pose | 0.834 | 0.733 | 0.803 | 0.591 |

best.pt 为 epoch 344（fitness 最高），最终 epoch 350 指标基本一致。
训练日志中 epoch 100 后指标即达 ~0.5+，300 epoch 后稳定在 0.80+。

### 续训 350 → 500 epoch（`yolo26n_pose_500c`）

从 m350 `best.pt` 继续训练 150 epoch（`optimizer=AdamW --lr0 0.0001 --warmup 1 --warmup_bias_lr 0.0`，
`cos_lr` 衰减到 0，imgsz=480，其余增强不变，0.31 小时）。best.pt 即 epoch 500：

| | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box | 0.871 | 0.753 | 0.852 | 0.550 |
| Pose | 0.847 | 0.728 | 0.807 | 0.593 |

相比 350 epoch 有小幅但一致的提升（box mAP50-95 +0.012，pose mAP50 +0.004 / mAP50-95 +0.002），
各子集（anime / wider / gif / 群像）也普遍略升（见下表）。

> 踩坑记录（续训时发现的两个 ultralytics 行为）：
> 1. `YOLO(ckpt).train(pretrained=False)` 会走 `weights = None if pretrained is False else self.model`，
>    即**静默从 yaml 重新初始化、从零训练**（首次尝试的 `yolo26n_pose_500` 实际是从零训 150 epoch，
>    只到 box 0.738 / pose 0.685）。`train_remote.py` 已改为 `pretrained=(model 不是 .yaml)`。
> 2. 显式指定 `optimizer=AdamW` 时 `warmup_bias_lr` 默认 0.1（只有 `optimizer=auto` 才置 0），
>    对已收敛模型前若干步 bias 学习率 0.1 会直接破坏权重（mAP 掉到 0.001），因此脚本默认 `--warmup_bias_lr 0.0`。

### 群像微调（`yolo26n_pose_ft_group`，最终模型）

针对“小头 / 群像”短板，用 `scripts/build_extra_group.py` 额外构建 4719 张 / 19735 实例补充训练集
（与原始 3509 张合并为 8228 张）：

| 补充来源 | 数量 | 标签方式 |
|---|---|---|
| WIDER 训练集未用池 `wx_*`（多脸优先 1100 + 单脸 350） | 1450 张 / 4776 实例 | MediaPipe（同原始流程） |
| WIDER val 集 `wv_*`（多脸优先 1400 + 单脸 300） | 1700 张 / 6184 实例 | MediaPipe |
| CrowdHuman val 集 `cx_*` | 19 张 / 159 实例 | wesjos 人头检测器 bbox |
| 二次元群像 `ax_*`（deepghs 未用池，每张 2~12 头，NSFW 过滤） | 900 张 / 5020 实例 | deepghs bbox -> 几何 3 点 |
| 合成群像 `gs_*`（原始 train 样本随机裁切/旋转/羽化拼贴，3~7 头/张，头宽 22~90px） | 650 张 / 3596 实例 | 标签随仿射变换 |

另留出 **group_eval 360 张 / 2254 实例** 只用于评估（不参与训练）：
WIDER 训练池多脸 `gw_` 110 张、WIDER val 多脸 `gv_` 100 张、二次元群像 `ga_` 80 张、合成群像 `gs_eval_` 70 张。

微调配置：从 500c best.pt 初始化，`imgsz=640`、80 epoch、`batch=64`、`AdamW lr0=0.0005`、`cos_lr`、
`warmup=1`、`warmup_bias_lr=0.0`、`mosaic=1.0`、`close_mosaic=15`，val 仍为原始 346 张 val（0.57 小时）。

| | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box | 0.874 | 0.799 | 0.879 | 0.586 |
| Pose | 0.861 | 0.786 | 0.850 | 0.663 |

#### 各阶段 / 各子集对比（box mAP50 / mAP50-95；pose mAP50 / mAP50-95）

| 子集 | m350 @480 | m500c @480 | ft_group @640 |
|---|---|---|---|
| full val（346） | 0.847/0.538 · 0.803/0.591 | 0.852/0.550 · 0.807/0.593 | **0.879/0.586 · 0.850/0.663** |
| anime（150） | 0.804/0.496 · 0.766/0.580 | 0.810/0.507 · 0.765/0.579 | **0.840/0.551 · 0.820/0.654** |
| chibi（24） | 1.000/0.828 · 0.927/0.900 | 1.000/0.812 · 0.927/0.905 | 1.000/0.837 · **0.930/0.899** |
| wider（100） | 0.883/0.608 · 0.839/0.608 | 0.888/0.625 · 0.847/0.614 | **0.930/0.719 · 0.903/0.753** |
| crowd（12，CrowdHuman 伪标签） | 0.838/0.441 · 0.769/0.488 | 0.825/0.442 · 0.775/0.485 | 0.848/0.355 · 0.774/0.397 |
| gif（60 退化帧） | 0.927/0.588 · 0.920/0.685 | 0.935/0.591 · 0.928/0.675 | 0.927/0.594 · 0.912/0.668 |
| group_eval 全部（360） | 0.761/0.481 · 0.724/0.519 | 0.765/0.494 · 0.734/0.527 | **0.872/0.626 · 0.846/0.683** |
| └ gw WIDER-train 群像 | 0.852/0.555 · 0.812/0.568 | 0.856/0.563 · 0.823/0.573 | **0.892/0.686 · 0.871/0.722** |
| └ gv WIDER-val 群像 | 0.845/0.574 · 0.815/0.587 | 0.849/0.584 · 0.818/0.592 | **0.888/0.690 · 0.875/0.744** |
| └ ga 二次元群像 | 0.828/0.548 · 0.800/0.640 | 0.836/0.558 · 0.805/0.648 | **0.856/0.576 · 0.830/0.668** |
| └ gs_eval 合成小头群像 | 0.423/0.160 · 0.386/0.224 | 0.430/0.160 · 0.389/0.228 | **0.861/0.479 · 0.791/0.519** |

补充对照：m500c 直接在 640 推理（不微调）为 full 0.848/0.544 · 0.809/0.601、group_all 0.758/0.507 · 0.733/0.550、
gs_eval 0.478/0.182 · 0.467/0.271 —— 说明群像/小头的大幅提升来自补充数据微调，而非单纯提高分辨率。
ft_group 在 480 推理同样大幅优于 m500c@480（full 0.868/0.568 · 0.837/0.636，gif 0.960/0.641 · 0.943/0.735，
group_all 0.859/0.586 · 0.822/0.625），GIF 退化帧上 480 略优于 640，工具保留 `--imgsz` 可选。
crowd 子集 mAP50-95 下降（0.441→0.355，P 0.938 / R 0.745）为已知取舍。

最终模型（ft_group best.pt）已随仓库开源：PyTorch checkpoint 位于 `models/christmas-head-pose.pt`，GGUF 位于 `models/gguf/`（已按 `--imgsz 640` 导出）。

> 踩坑记录：ultralytics 保存 checkpoint 时会把 EMA 转成 FP16（`save_model` 中
> `deepcopy(ema).half()`、`strip_optimizer` 中 `.half()`）。本次训练有几个 neck 层 BN 的
> `running_var` 超过 FP16 上限 65504 被截断，导致保存的 checkpoint 重新加载后推理输出乱框
> （训练中 FP32 验证完全正常，仅保存后损坏）。`train_remote.py` 的 `patch_fp32_checkpoints()`
> 在保存/strip 时屏蔽 `nn.Module.half`，使 checkpoint 以 FP32 落盘后问题解决
> （重新验证 best.pt：pose mAP50 0.803，与训练时一致）。

## GGUF 格式与导出

自定义拆分（llama.cpp 不认识该架构，不是 LLM 权重格式）：

- `christmas-head-pose-mmproj.gguf`：backbone 图像编码器（`model.0.*` ~ `model.10.*`，约 1.7M 参数）
- `christmas-head-pose.gguf`：neck + pose head（`model.13.*` ~ `model.23.*`，约 1.0M 参数）
- 权重 F32，tensor 名保持原 PyTorch state_dict 名称；metadata 内嵌 `model_yaml`（Ultralytics 层图 JSON）、
  `names`、`kpt_shape`、`flip_idx`、`imgsz`、`split_layer` 等，本地工具据此重建 `PoseModel` 并 `load_state_dict`。
- `convert_to_gguf.py --verify` 会回读两个 GGUF 并对比原模型推理输出（max |diff| = 0）。

导出命令：

```bash
python scripts/convert_to_gguf.py --ckpt models/christmas-head-pose.pt --outdir models/gguf --imgsz 640 --verify
```
