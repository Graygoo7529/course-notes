# 从“清理低质噪音”到“守卫系统把控权”：AI 编程与智能体浪潮下的技术社区舆论研究

《大数据与舆论分析导论》期末研究项目（B 类实证分析，最终交付标准学术论文 PDF）。

- **研究计划与核心思路**：[docs/01-研究计划与核心思路.md](docs/01-研究计划与核心思路.md)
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
│   └── 01-研究计划与核心思路.md      # 研究问题、理论思考、跨课启发与关键 Idea
├── src/
│   └── ai_coding_control/          # 核心测量、有符号网络、二部协同图与制图模块
├── tests/                          # 单元测试（默认不依赖私有或未入库原始数据）
├── data/                           # 本地原始与清洗后 Parquet 数据（Git 忽略）
├── outputs/                        # 统计结果表与缓存（Git 忽略）
└── paper/                          # 期末论文文稿、矢量图表与 BibTeX 文献库
```
