# CUHK Student 划分

在项目根目录运行 `uv run python scripts/prepare_dataset.py --download`。清单只包含匿名文件标识和压缩包内相对路径，不包含照片。JSON 供训练与评测读取，CSV 供人工核对。不要将 `data/raw/` 或 `data/processed/` 打包进仓库。

种子 `2026`，按身份打乱，131 人训练、19 人验证、38 人测试。JSON 按 UTF-8、LF 计算的 SHA-256 为 `bb4c6b83ae64edce773a4ace28eb448e13ccd031e57968bc6855509ed5e47517`。重新准备数据时，如生成划分与原清单不一致，脚本会停止而非覆盖已有划分。
