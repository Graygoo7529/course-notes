# 多模型融合的高质量人脸素描生成与矢量化系统

《深度学习应用》期末综合考核项目：围绕公开人脸素描配对基准（CUFS / CUFSF），建立**“① 纯卷积回归基线（Res-FCN） → ② 注意力门控 U-Net 监督版 → ③ 门控 U-Net + PatchGAN 条件生成对抗版 → ④ Stable Diffusion LoRA 微调与 cGAN 先验引导精修融合版”**的四阶演进实验体系，并统一输出**连续灰度素描、自适应二值线稿与分段三次贝塞尔 SVG 矢量图**。

- **理论与技巧设计详解**：[深度学习应用（x）：期末作业整体思路和技巧设计详解](../../../深度学习应用/深度学习应用（x）：期末作业整体思路和技巧设计详解.md)
- **分阶段实施计划与可行性论证**：[docs/01-完整执行计划与可行性分析.md](docs/01-完整执行计划与可行性分析.md)

## 环境配置与基础检查

本项目采用 `uv` 维护独立虚拟环境（Python 3.12 + PyTorch 2.10 CUDA 12.8），不依赖系统全局 Python 或已激活的 Conda 环境；大体积公开数据集与预训练底座模型默认只读引用自 `D:\datasets\` 与 `D:\models\`。

```powershell
cd D:\project\MyCourse\projects\deep_learning\05_final_face_sketch_synthesis

# 安装锁定核心依赖
uv sync --locked

# 静态类型检查
uv run python -m ty check

# 运行单元测试（数据防泄漏划分、四算子前向反向契约、对抗缓冲池、指标与 SVG 矢量化）
uv run python -m unittest discover -s tests -v

# 运行本机 CUDA 张量与全算子链路探针
uv run python scripts/check_env.py --require-cuda
```

需要运行第四阶段 Stable Diffusion LoRA 微调与 LPIPS/FID 深层感知评测时，按需同步可选依赖组：

```powershell
uv sync --extra metrics --extra diffusion
```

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
│   │   ├── splits.py                    # 按人物身份 ID 分层防泄漏划分与清单校验
│   │   └── transforms.py                # 双眼水平相似变换配准与照片/素描同种子同步增强
│   ├── models/
│   │   ├── cnn_baseline.py              # 算子一：无跳连 Res-FCN 全卷积编码-残差-解码器
│   │   ├── gated_unet.py                # 算子二/三生成器：可开关注意力门控跳跃连接 U-Net
│   │   ├── patchgan.py                  # 算子三判别器：70×70 条件 PatchGAN（含谱归一化与中间层特征输出）
│   │   └── lora_layers.py               # 算子四与融合组件：零偏初始化 LoRA 低秩适配层与潜空间精修契约
│   ├── losses/
│   │   ├── reconstruction.py            # L1 / L2 与多尺度 Sobel 梯度幅值/方向结构损失
│   │   ├── feature_loss.py              # 多尺度 U-Net 结构特征损失与判别器中间层特征匹配 (Feature Matching)
│   │   └── adversarial.py               # LSGAN / BCE / Hinge 对抗损失与历史假样本重放缓冲池
│   ├── evaluation/
│   │   └── metrics.py                   # PSNR、高斯窗 SSIM 与多随机种子采样多样性统计
│   └── postprocess/
│       └── vectorize.py                 # 局部自适应连通去噪二值化 + 三次贝塞尔曲线拟合导出 SVG
├── scripts/
│   └── check_env.py                     # 环境、GPU 混合精度前向反向与 SVG 导出自检脚本
└── tests/                               # 核心数据流、算子形状梯度与矢量化契约测试
```
