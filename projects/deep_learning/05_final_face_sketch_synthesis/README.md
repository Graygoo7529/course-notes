# 多模型融合的高质量人脸素描生成与矢量化系统

《深度学习应用》期末综合考核项目。用 CUFS 中的 **CUHK Student 188 对**照片与画师素描，训练 Res-FCN、门控 U-Net、条件 PatchGAN 和 Stable Diffusion 1.5 风格 LoRA。最后尝试把 cGAN 输出作为扩散重绘的起点，比较灰度素描、二值线稿和 SVG。

- **独立测试已完成**：[冻结方案与 38 人测试](docs/09-冻结方案与独立测试.md) · [论文与整体架构](../07_final_submission/report/报告.md) · 608 次尝试、578 张有效，六路共同 33 人，三路四种子共同 17 人。不据测试结果调整模型。
- **开测前的开发证据**：[六路统一验证、重训和感知指标](docs/08-六路统一验证与训练复现.md) · [验证复现命令](#六路统一验证) · 本机 `outputs/repro-21/val-report.html` 仅为 19 人验证。
- **整体画风切换**：[铅笔素描、透明水彩、彩色漫画与 LoRA 开关对照](docs/07-跨媒介LoRA与整体画风切换.md) · 本机生成后打开 `outputs/media/portraits/index.html`
- **整体技术路线**：[架构、可编辑笔画的训练与局部重绘](docs/06-整体架构与可编辑笔画.md)（区分已跑通的路线、单图小实验和下一步设计）
- **素描画笔**：[FS2K 加训对照与自然语言笔触设计](docs/05-FS2K加训与画笔控制.md)
- **多风格实验**：[FS2K 三类与 APDrawing 的下载、核验、训练与动态切换](docs/04-FS2K与APDrawing.md)
- **期末报告素材库**：[局部笔触、训练曲线、梯度诊断、融合原理与网页设计](docs/03-期末报告素材库.md) · [整体架构 SVG](docs/人像创作系统架构.svg)
- **配对基线与首轮验证结果**：[docs/02-CUHK数据与首轮实验.md](docs/02-CUHK数据与首轮实验.md)（历史开发记录）
- **理论与技巧设计详解**：[深度学习应用（x）：期末作业整体思路和技巧设计详解](../../../深度学习应用/深度学习应用（x）：期末作业整体思路和技巧设计详解.md)
- **分阶段实施计划与可行性论证**：[docs/01-完整执行计划与可行性分析.md](docs/01-完整执行计划与可行性分析.md)

## 环境配置与基础检查

在本项目根目录执行。锁定环境为 Windows AMD64、Python 3.12、PyTorch 2.10 CUDA 12.8。原始数据、处理后图像、底座和实验输出分别位于 `data/raw/`、`data/processed/`、`checkpoints/`、`outputs/`，均不进 Git。保留轻量的 JSON/CSV 划分清单。

```powershell
# 只做前三条配对路线可用 uv sync --locked；完整检查、SD 生成与感知计分使用两个 extra
uv sync --locked --extra diffusion --extra metrics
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

### 可选：分离对抗项与特征匹配

在本目录用 `uv run python -m scripts.ablate_gan --init "$root/unet-gn/best.pt" --out "$root/ablation" --epochs 24`。三组从同一监督权重开始，分别继续监督、加入对抗项、再加入判别器特征匹配。逐组重置数据与优化器，核对增强后的输入张量摘要。另存各组的 JSON 曲线和固定末轮生成器，不替换原权重。见[第 18 章的结果和限制](../06_controllable_portrait_studio/docs/18-设计绘画与评审.md#2-已有-gan-多做了什么)。

## 从权重推理和评测

以下使用上一步的 `$root`。如直接查看本机实验，改为 `$root = "outputs/pilot"`，并为 `--out` 另取新名。省略 `--lora` 时只评测前三条。默认用验证集；冻结方法后才显式指定 `--split test`。

```powershell
$models = @("--cnn", "$root/cnn/best.pt", "--unet", "$root/unet-gn/best.pt", "--gan", "$root/gan-gn/best.pt")
uv run --extra diffusion python scripts/evaluate.py @models --lora "$root/lora" --out "$root/validation"
uv run --extra diffusion python scripts/evaluate.py @models --lora "$root/lora" --fusion-strength 0.60 --out "$root/equal-strength"
```

打开 `comparison.png` 查看固定前六人。`scores.csv` 为逐人指标，`summary.json` 记录各自分母、被过滤项与共同样本均值。每个样本目录中包含原图、画师稿、各模型灰度图、`*_binary.png` 与 `.svg`，扩散结果另存 `*_native.png`。不把被过滤的占位图计入统计。脚本面向已配准的配对数据，不对任意生活照自动做人脸定位。

## 六路统一验证

先按上文准备数据、SD 1.5 和四组自训权重。以下命令在 `05` 根目录用 PowerShell 运行，默认验证；每次换新输出路径。使用本机这次重训的权重时将 `$root` 设为 `outputs/repro-21`。离线重算已有结果只需最后两条命令和已校验的感知权重，不需要重跑生成器。

```powershell
uv sync --locked --extra diffusion --extra metrics
# 仅首次取权重需联网，约 340 MB；省略 --download 只检查本地缓存和前向
uv run --locked --extra metrics python scripts/prepare_metrics.py --download
$root = "outputs/repro"
$models = @("--cnn", "$root/cnn/best.pt", "--unet", "$root/unet-gn/best.pt", "--gan", "$root/gan-gn/best.pt")
$v = "$root/val-matrix"
$m = "$root/val-scores"
uv run --locked --extra diffusion python scripts/evaluate.py @models --lora "$root/lora" --out $v --multiseed --equal-strength-control
uv run --locked --extra metrics python scripts/score_evaluation.py $v --out $m
uv run python scripts/export_evaluation.py $v $m --out "$root/validation.html"
```

- `--multiseed`：三路扩散按配置跑 42、1024、2026、3407，主种子不重复，三路配对模型每人只跑一次。`--equal-strength-control` 另跑主种子 0.60 融合，不混入 0.35 组。单种子也可单独计分。`evaluate.py` 的原 `scores.csv` 与 `means` 仍是生成时的快速指标，配对模型使用浮点输出。
- **报告用 `$m/summary.json`**：在同一批无损 8 位灰度稿上重新计算全部质量指标。`common` 为六路交集，`with_control.common` 加入强度对照；`available` 按各路实际分母。`cases.csv` 包含过滤项，`diversity.csv` 按人列有效种子。`--device cuda` 可选，默认在 CPU 计分。旧先导输出没有逐次摘要，不作为本版计分输入。
- 离线页只接受含等强度对照和多种子的**验证集**，默认不嵌入照片。显式 `--photos` 可生成含源图的本地版；图片、网页和权重均不入 Git，不公开分发。

## 从首轮结果重建报告素材

```powershell
# 本机首轮目录为 outputs/pilot；上文复现则使用 outputs/repro
uv run python scripts/report_materials.py --pilot "$root" --gradients
```

输出在 `outputs/report/`。省略 `--gradients` 只用验证输出和训练日志重建局部图、曲线与像素统计，不回传梯度。仓库跟踪笔记、结构图和生成脚本；训练图像、结果图和模型权重仅在本机，复制文档时请一并保留所需的相对图片路径。

只需完成 CUHK 数据准备，即可用 CPU 复现[从位图拟合 192 笔的教学实验](docs/06-整体架构与可编辑笔画.md)。使用新目录，它不修改模型权重：

```powershell
uv run python scripts/fit_strokes.py --device cpu --out outputs/report/stroke-fit-repro
```

## 目录与模块架构

```text
05_final_face_sketch_synthesis/
├── configs/
│   └── default.toml                     # 统一数据路径、模型结构、GAN/LoRA/融合与矢量化超参数
├── docs/
│   └── 01～08 与架构 SVG                 # 原计划、实测、报告素材、风格实验和统一验证
├── src/face_sketch/
│   ├── config.py                        # 强类型不可变实验配置契约
│   ├── data/
│   │   ├── cuhk.py                      # 识别文件名、清理扫描边缘、配对 Dataset
│   │   ├── styles.py                    # 读取 FS2K 与 APDrawing 作者存档
│   │   ├── splits.py                    # 按人物身份 ID 分层防泄漏划分与清单校验
│   │   └── transforms.py                # 双眼水平相似变换配准与照片/素描同种子同步增强
│   ├── experiment.py                    # 训练、验证与权重重载的共用约定
│   ├── diffusion.py                     # 底座版本和校验值、图生图构图
│   ├── media.py                         # 合成彩稿、分媒介起稿及适配器对照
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
│   │   ├── metrics.py                   # PSNR、高斯窗 SSIM 与多随机种子采样多样性统计
│   │   └── perceptual.py / cohort.py     # LPIPS、FID、风格与配对统计
│   └── postprocess/
│       └── vectorize.py                 # 局部自适应连通去噪二值化 + 三次贝塞尔曲线拟合导出 SVG
├── scripts/
│   ├── check_env.py                     # 小规模 GPU 运算及 SVG 自检，不代表正式训练
│   ├── prepare_dataset.py / prepare_sd.py / prepare_media.py
│   ├── train.py / train_sd_lora.py
│   ├── audit_styles.py / compare_styles.py / style_gallery.html
│   ├── report_materials.py
│   ├── fit_strokes.py                   # 从训练画稿的眉眼局部拟合可编辑线段
│   ├── evaluate.py / prepare_metrics.py / score_evaluation.py
│   └── export_evaluation.py / evaluation.html
└── tests/                               # 核心数据流、算子形状梯度与矢量化契约测试
```
