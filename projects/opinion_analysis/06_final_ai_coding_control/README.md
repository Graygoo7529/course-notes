# 提速与放权：AI 编程技术社区中的评价框架与观点交锋

《大数据与舆论分析导论》期末研究项目（B 类实证分析，最终交付标准学术论文 PDF）。

以 Hacker News 2025—2026 年的讨论为主，研究发言者如何评价 AI 编程的效率、界定人的核验责任，以及认知债等关切如何随时间和对话变化。

- **当前研究计划**：[研究问题、分析设计与 60 串预研清单](docs/02-研究计划.md)
- **定库结果**：[三尺度实验与试读发现](docs/03-样本定库与三尺度实验.md) · [样本清单](docs/样本清单.csv)
- **下一步**：[独立盲核手册](docs/04-盲核手册.md)，在本地打开 `outputs/review/review.html`
- **选题沿革**：[初始思路](docs/01-初始思路.md)
- **前期数据探针与交互选题展示页**：`references/opinion_final_ai_slop/`

## 环境与校验

本项目使用 `uv` 管理独立虚拟环境（Python 3.12），不依赖全局 Python 或其他子项目环境。在当前目录执行：

```powershell
uv sync --locked
uv run python -m ty check
uv run python -m unittest discover -s tests -v
```

## 复现实验

在项目根目录依次执行。只有第一条命令联网，使用公开的 HN 官方接口和 Algolia，不需要模型、密钥或 GPU。

```powershell
uv run python -m ai_coding_control.hn
uv run python -m ai_coding_control.corpus
uv run python -m ai_coding_control.review
```

1. `hn` 按清单抓取 60 个主串和 3 个专题串。`data/hn.sqlite` 按来源与 ID 缓存，可中断续取；重跑不会刷新已取记录。要另取新快照，给 `hn` 和 `corpus` 指定相同的新 `--cache` 路径。缓存含公开账号名，仅供本地核对。
2. `corpus` 离线生成 `data/hn/{stories,comments,replies}.parquet`。`outputs/hn/` 下的 `threads.csv`、`coverage.csv`、`summary.json`、`term_rates.csv` 分别记录逐串计数、节点差异、结构统计和术语基线。换快照时可用 `--data`、`--output` 另存。
3. `review` 从 `--data` 读取，写入 `--output`（默认 `outputs/review/`）。盲核者只看 `review.html`，不看 `key.json` 和 `development.json`。先导出作答进度再切换批次；JSON 答案保存在本地，不提交 Git。

## 目录约定

```text
06_final_ai_coding_control/
├── docs/
│   ├── 01-初始思路.md              # 原始选题与备选方向
│   ├── 02-研究计划.md              # 预研结果、研究设计与论文结构
│   ├── 03-样本定库与三尺度实验.md    # 数据口径、结构与术语实测
│   ├── 04-盲核手册.md              # 评论与往返对话的判据
│   └── 样本清单.csv                 # 编号、时期、标题组与候选串数
├── src/
│   └── ai_coding_control/          # 讨论树测量与分析模块
├── tests/                          # 单元测试（默认不依赖私有或未入库原始数据）
├── data/                           # 本地原始与清洗后 Parquet 数据（Git 忽略）
├── outputs/                        # 统计结果表与缓存（Git 忽略）
└── paper/                          # 期末论文文稿、矢量图表与 BibTeX 文献库
```
