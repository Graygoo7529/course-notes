# NT-SSM：从邻居对分解到类型感知优化

机器学习期末项目，范围限 E0–E2。研究问题是：双向竞争、整体缩放负分数、区分竞争方向和区分信息来源，各自带来什么变化？

- [代码阅读报告](report/代码阅读报告.md) · [算法实验报告](report/算法实验报告.md) · [生成两份自包含正式 PDF](report/README.md#本地重排)
- [预先确定的实验设计](docs/01-整体计划与实验设计.md) · [源码与公式](docs/02-源码阅读与公式对应.md) · [实验记录](docs/03-实验记录与问题分析.md)
- [论文（ICML 2026）](https://proceedings.mlr.press/v306/lee26w.html) · [官方代码固定版本](https://github.com/geon0325/NT-SSM/tree/da8655ef0b331e5fb2b6e5ceb05756b2f8c8aa05)
- `configs/upstream.txt` 逐文件锁定官方 Git blob；`configs/protocol.toml` 固定划分名称、参数、种子与候选。原文表 1 的数字只作对照，不是本项目实测。

## 已归档的结果

**两个问题，两张表。** [主实验](results/summary.csv)中，LastFM 的 NDCG@20 由 A 的 0.20983 提高至 E 的 0.26563；MovieLens-1M 由 0.19978 提高至 0.28678，但分方向的 D 达到 0.30003。[独立固定参照](results/ml-1m-fixed-run-sh.csv)采用作者 `run.sh` 中的系数，在 MovieLens-1M 上得到 0.32175，与论文表 1 的 0.3216 接近。此配置不参与主实验的选参。查看[结果表与图索引](report/README.md)和[实验分析](docs/03-实验记录与问题分析.md)。

## 从空目录状态复现

在本目录运行。环境为 Windows x64、uv、CPython 3.12、PyTorch 2.10.0+cu128；正式实验及 E0 官方编码器需要兼容的 NVIDIA GPU。无需从系统 Python 或其他课程项目导入包。

```powershell
uv sync --locked
uv run python -m scripts.prepare
uv run python -m scripts.e0
uv run python -m pytest -q
uv run python -m ty check
uv run python -m scripts.annotate
uv run python -u -m scripts.experiment
uv run python -m scripts.summarize
uv run python -m scripts.reference
uv run python -m scripts.replay lastfm
uv run python -m scripts.replay ml-1m
uv run python -m scripts.replay ml-1m --fixed
uv run python -m scripts.figures
```

1. `prepare` 下载选定的上游文件至 `upstream/`，两个数据集的六个原始划分至 `data/`，核验字节与固定版本相符；遇到不同内容会停止，不覆盖本地修改。已有文件可离线复核。单独的注释生成命令见 [annotated/](annotated/README.md)。
2. `e0` 调用作者的编码器、损失、正则与评价实现，和自写代码、稠密参考解、有限差分比对。任何一项超差即退出，全部通过才写 `results/e0.json`。
3. `experiment` 是本项目的等价计算与独立训练流程，**不是直接执行原仓库的 `main.py`**。默认顺序为每个数据集 24 次筛选、15 次确认，再对冻结的检查点做测试。逐轮曲线、最佳初始嵌入、运行清单等保存在 `outputs/main/`。不与其他进程共写该目录。
4. 中断后重复运行同一命令会跳过已完成的试验，未完成的一次从头训练。更改配置或核心实现，请指定新的 `--out outputs/另一次实验`；可用 `--protocol` 传新配置。汇总命令用 `--root` 指向相应运行目录，`--dest` 指向新的结果目录，以免覆盖已归档结果。
5. `reference` 在默认主实验目录中单独验证 MovieLens-1M 的 `run.sh` 固定系数，**不参加选参**。`replay` 用作者的原始编码器、候选筛选和指标函数逐个复核主试验的检查点，不再训练。`figures` 由归档 CSV 绘图，无需读取权重。
6. `results/` 保存可核对的精简表，不提交模型、缓存和数据。检查点 `initial.pt` 保存的是**最佳轮对应的可学习 ID 表**，而不是随机初值或最终传播表示；复评必须再做图传播。

## 阅读与交付

`src/lightgcn.py` 定义传播、评分与排序，`src/dataset.py` 负责训练图和候选构造。两份报告在 `report/` 中独立成文、自包含可读。使用[本地重排命令](report/README.md#本地重排)即可从归档结果导出 `submission/代码阅读报告_学号.pdf`、`submission/算法实验报告_学号.pdf` 及仅含这两份 PDF 的 `submission/机器学习期末作业_学号.zip`（如需附带本地复核代码与表格可加 `--with-attachments`）。不需要重新训练；默认文件名中的“学号”须替换，勿提交整棵 `submission/`（含审阅稿）。
