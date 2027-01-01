# 提速与放权：AI 编程技术社区中的评价框架与观点交锋

《大数据与舆论分析导论》期末研究项目（B 类实证分析，最终交付标准学术论文 PDF）。

以 Hacker News 2025—2026 年的讨论为主，研究发言者如何评价 AI 编程的效率、界定人的核验责任，以及认知债等关切如何随时间和对话变化。

- **当前研究计划**：[研究问题、分析设计与 60 串预研清单](docs/02-研究计划.md)
- **选题沿革**：[初始思路](docs/01-初始思路.md)
- **前期数据探针与交互选题展示页**：`references/opinion_final_ai_slop/`

## 环境与校验

本项目使用 `uv` 管理独立虚拟环境（Python 3.12），不依赖全局 Python 或其他子项目环境。在当前目录执行：

```powershell
uv sync --locked
uv run python -m ty check
uv run python -m unittest discover -s tests -v
```

## 目录约定

```text
06_final_ai_coding_control/
├── docs/
│   ├── 01-初始思路.md              # 原始选题与备选方向
│   └── 02-研究计划.md              # 预研结果、研究设计与论文结构
├── src/
│   └── ai_coding_control/          # 讨论树测量与分析模块
├── tests/                          # 单元测试（默认不依赖私有或未入库原始数据）
├── data/                           # 本地原始与清洗后 Parquet 数据（Git 忽略）
├── outputs/                        # 统计结果表与缓存（Git 忽略）
└── paper/                          # 期末论文文稿、矢量图表与 BibTeX 文献库
```
