# 多模型融合的高质量人脸素描生成与矢量化系统

《深度学习应用》期末综合考核项目。用 CUFS 中的 **CUHK Student 188 对**照片与画师素描，训练 Res-FCN、门控 U-Net、条件 PatchGAN 和 Stable Diffusion 1.5 风格 LoRA。最后尝试把 cGAN 输出作为扩散重绘的起点，比较灰度素描、二值线稿和 SVG。

- **实际数据与首轮验证结果**：[docs/02-CUHK数据与首轮实验.md](docs/02-CUHK数据与首轮实验.md)（当前进度以此为准，尚未做最终测试）
- **理论与技巧设计详解**：[深度学习应用（x）：期末作业整体思路和技巧设计详解](../../../深度学习应用/深度学习应用（x）：期末作业整体思路和技巧设计详解.md)
- **分阶段实施计划与可行性论证**：[docs/01-完整执行计划与可行性分析.md](docs/01-完整执行计划与可行性分析.md)

## 环境配置与基础检查

在本项目根目录执行。锁定环境为 Windows AMD64、Python 3.12、PyTorch 2.10 CUDA 12.8。原始数据、处理后图像、底座和实验输出分别位于 `data/raw/`、`data/processed/`、`checkpoints/`、`outputs/`，均不进 Git。保留轻量的 JSON/CSV 划分清单。

```powershell
# 只做前三条配对路线可用 uv sync --locked；完整工程检查和 SD 需 diffusion 依赖
uv sync --locked --extra diffusion
uv run python -m ty check
uv run python -m unittest discover -s tests -v
uv run python scripts/check_env.py --require-cuda
```

## 数据与模型准备

数据仅供非商业研究，请先阅读[来源、引用及使用条件](docs/02-CUHK数据与首轮实验.md)。`--download` 在本地缺包时从 Kaggle 获取约 119 MB 的 v1 存档。也可自行下载并放至 `data/raw/cuhk-kaggle-v1.zip`，去掉该参数即可离线处理。不会解压其余未配对图像。

```powershell
uv run python scripts/prepare_dataset.py --download
# 仅扩散路线需要：约 2.74 GB，固定 revision，校验四份 safetensors
uv run --extra diffusion python scripts/prepare_sd.py
```

检查 `outputs/cuhk_preview.png`（六个训练样本的原始与预处理对照）和 `outputs/cuhk_audit.json`，再开始训练。若已有划分清单与数据不符，脚本会停止。

## 复现首轮训练

`--out` 必须是新目录。下方用 `outputs/repro` 避免覆盖本机已有的 `outputs/pilot`。训练默认用 CUDA；前三条也可指定 `--device cpu`。SD 微调需要支持 BF16 的 CUDA 显卡。

```powershell
$root = "outputs/repro"
uv run python scripts/train.py cnn --epochs 40 --out "$root/cnn"
uv run python scripts/train.py unet --epochs 40 --out "$root/unet-gn"
uv run python scripts/train.py gan --epochs 24 --init "$root/unet-gn/best.pt" --out "$root/gan-gn"
uv run --extra diffusion python scripts/train_sd_lora.py --steps 500 --batch-size 2 --out "$root/lora"
```

前三条均保存 `best.pt`（验证集 SSIM 最高）、`last.pt`、`history.csv`、`run.json`、`config.toml`。GAN 权重含判别器；`--init` 只用监督权重初始化生成器，并非断点续训。LoRA 保存 `pytorch_lora_weights.safetensors`、`history.csv` 和 `run.json`。未指定轮数或步数时使用 `configs/default.toml` 中的长训练计划，不等于本轮设置。

## 从权重推理和评测

以下使用上一步的 `$root`。如直接查看本机实验，改为 `$root = "outputs/pilot"`，并为 `--out` 另取新名。省略 `--lora` 时只评测前三条。默认用验证集；冻结方法后才显式指定 `--split test`。

```powershell
$models = @("--cnn", "$root/cnn/best.pt", "--unet", "$root/unet-gn/best.pt", "--gan", "$root/gan-gn/best.pt")
uv run --extra diffusion python scripts/evaluate.py @models --lora "$root/lora" --out "$root/validation"
uv run --extra diffusion python scripts/evaluate.py @models --lora "$root/lora" --fusion-strength 0.60 --out "$root/equal-strength"
```

打开 `comparison.png` 查看固定前六人。`scores.csv` 为逐人指标，`summary.json` 记录各自分母、被过滤项与共同样本均值。每个样本目录中包含原图、画师稿、各模型灰度图、`*_binary.png` 与 `.svg`，扩散结果另存 `*_native.png`。不把被过滤的占位图计入统计。脚本面向已配准的配对数据，不对任意生活照自动做人脸定位。

## 目录与模块架构

```text
05_final_face_sketch_synthesis/
├── configs/
│   └── default.toml                     # 统一数据路径、模型结构、GAN/LoRA/融合与矢量化超参数
├── docs/
│   └── 01-完整执行计划与可行性分析.md    # 六阶段路线图、显存耗时测算与评分点对齐表
├── src/face_sketch/
│   ├── config.py                        # 强类型不可变实验配置契约
│   ├── data/
│   │   ├── cuhk.py                      # 识别文件名、清理扫描边缘、配对 Dataset
│   │   ├── splits.py                    # 按人物身份 ID 分层防泄漏划分与清单校验
│   │   └── transforms.py                # 双眼水平相似变换配准与照片/素描同种子同步增强
│   ├── experiment.py                    # 训练、验证与权重重载的共用约定
│   ├── diffusion.py                     # 底座版本和校验值、图生图构图
│   ├── models/
│   │   ├── cnn_baseline.py              # 算子一：无跳连 Res-FCN 全卷积编码-残差-解码器
│   │   ├── gated_unet.py                # 算子二/三生成器：可开关注意力门控跳跃连接 U-Net
│   │   ├── patchgan.py                  # 算子三判别器：70×70 条件 PatchGAN（含谱归一化与中间层特征输出）
│   │   └── lora_layers.py               # 算子四与融合组件：零偏初始化 LoRA 低秩适配层与潜空间精修契约
│   ├── losses/
│   │   ├── reconstruction.py            # Sobel 横纵梯度与幅值损失
│   │   ├── feature_loss.py              # 多尺度 U-Net 结构特征损失与判别器中间层特征匹配 (Feature Matching)
│   │   └── adversarial.py               # LSGAN / BCE / Hinge 对抗损失与历史假样本重放缓冲池
│   ├── evaluation/
│   │   └── metrics.py                   # PSNR、高斯窗 SSIM 与多随机种子采样多样性统计
│   └── postprocess/
│       └── vectorize.py                 # 局部自适应连通去噪二值化 + 三次贝塞尔曲线拟合导出 SVG
├── scripts/
│   ├── check_env.py                     # 小规模 GPU 运算及 SVG 自检，不代表正式训练
│   ├── prepare_dataset.py / prepare_sd.py
│   ├── train.py / train_sd_lora.py
│   └── evaluate.py
└── tests/                               # 核心数据流、算子形状梯度与矢量化契约测试
```
