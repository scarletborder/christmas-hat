# Christmas Hat — 头部 3 关键点检测 + 自动戴圣诞帽

基于从零训练的 **YOLO26n-pose** 超轻量模型（1 类 `head` + 3 个关键点），对静态图片与 GIF 自动检测头部并戴上圣诞帽。

| idx | 名称 | 含义 |
|-----|------|------|
| 0 | `left_anchor` | 画面左侧帽檐贴合点（贴合颅骨轮廓，忽略猫耳/呆毛/发饰） |
| 1 | `right_anchor` | 画面右侧帽檐贴合点 |
| 2 | `head_top` | 颅顶中心点 |

角度 `atan2(y1 - y0, x1 - x0)`，配合 `head_top` 判定朝向，支持 360° 歪头/倒立。

> 模型训练、数据集构建与 GGUF 导出说明请参阅 **[train.md](train.md)**。

## 目录结构

```
christmas_hat.py            本地 Python 工具：加载 GGUF 模型，对图片/GIF 检测头部并戴圣诞帽
models/
  christmas-head-pose.pt              最终微调 checkpoint（PyTorch FP32，可用于自行导出）
  gguf/
    christmas-head-pose.gguf          neck + pose head（layers 11..23）
    christmas-head-pose-mmproj.gguf   backbone（layers 0..10）
hat.png                     圣诞帽素材（RGBA）
example/                    示例静态图片与 GIF
output/                     戴帽结果（默认输出目录）
```

## 环境安装

需要 Python 3.10+，依赖：`torch`、`ultralytics`、`opencv-python`、`numpy`、`pillow`、`gguf`（`christmas_hat.py` 通过 `scripts/convert_to_gguf.py` 中的 `load_split_gguf` 读取 GGUF）。

```bash
pip install torch ultralytics opencv-python numpy pillow gguf
```

## 使用方法

```bash
python christmas_hat.py --input example --output output --conf 0.35
```

Windows 下如使用仓库内的虚拟环境：

```powershell
.\.venv312\Scripts\python.exe christmas_hat.py --input example --output output --conf 0.35
```

- **静态图片**：Pillow 打开（RGBA 透明背景铺白底）-> 检测 -> 按锚点帧仿射变换贴 `hat.png`（自动检测白色帽檐 bbox）
- **GIF**：Pillow 逐帧 RGBA 合成（处理局部增量更新/disposal）-> 透明底铺白 -> 批量推理 -> IoU 跟踪稳定 track_id -> 1~2 帧漏检线性插值补齐 -> 角度 unwrap + One Euro 滤波平滑 -> 逐帧渲染 -> 按原始每帧时长保存动画 GIF

常用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--input` / `--output` | `example` / `output` | 输入图片/GIF 文件或目录、输出目录 |
| `--hat` | `hat.png` | 圣诞帽素材路径 |
| `--model` / `--mmproj` | `models/gguf/...` | GGUF 主模型与 backbone 路径 |
| `--conf` / `--iou` | `0.35` / `0.5` | 置信度 / NMS IoU 阈值 |
| `--imgsz` | `640` | 推理尺寸（480 在 CPU 上约快 1.8× 且低分辨率 GIF 略好） |
| `--device` | `cpu` | 推理设备（如 `cpu`、`0`） |
| `--bg` | `255.0` | 透明像素背景灰度值 |
| `--hat-scale` | `1.12` | 帽檐宽 / 锚点距比例 |
| `--hat-size` | `1.0` | 圣诞帽相对大小常数倍率 |
| `--hat-drop` | `0.0` | 帽子下移量（锚点宽比例） |
| `--hat-rot` | `0.0` | 额外旋转偏移（度） |
| `--max-gap` | `2` | 跟踪允许的最大漏检帧间隔 |
| `--no-smooth` | 关闭 | 关闭时序平滑 |
| `--debug` | 关闭 | 输出关键点 / 跟踪调试图 |
| `--json` | 关闭 | 输出检测结果 JSON |

## 许可证

- 本项目代码采用 [MIT License](LICENSE) 开源。
- 模型权重基于 Ultralytics YOLO26 从零训练，使用时请同时遵守 [Ultralytics](https://github.com/ultralytics/ultralytics) 的许可证条款（AGPL-3.0 或商业许可）。
- 训练数据来源及版权说明见 [train.md](train.md#数据集3509-train--346-val11049--1169-个实例)，各数据集遵循其原始许可证；`hat.png` 与 `example/` 素材版权归原作者所有，仅作示例用途。

## 引用与致谢

本项目使用了以下开源项目与数据集，使用前请遵循其各自许可并引用原始工作：

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)：模型架构与训练框架
- WIDER FACE、CrowdHuman、`deepghs/anime_head_detection`、MediaPipe Face Landmarker，以及 Q 版头像与 GIF 数据集（详见 [train.md](train.md)）

如需引用本项目，可使用：

```bibtex
@software{christmas_hat,
  title  = {Christmas Hat: Head Keypoint Detection and Automatic Santa Hat Overlay},
  year   = {2026},
  url    = {https://github.com/scarletborder/christmas-hat}
}
```
