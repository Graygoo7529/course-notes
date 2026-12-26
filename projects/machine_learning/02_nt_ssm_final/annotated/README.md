# 核心代码中文注释

在项目根目录运行 `uv run python -m scripts.prepare` 后，执行 `uv run python -m scripts.annotate`。生成 `annotated/generated/` 中的带注释阅读副本，原始文件不动；每条注释用 `原 L行号` 标记固定版本的行号。脚本会核验每份副本与原文件的抽象语法树一致。

阅读顺序建议为 `data/ui_graph.py`、`util/sampler.py`、`model/graph/LightGCN.py`、`model/graph/LightGCN_NT.py`、`base/graph_recommender.py`、`util/evaluation.py`。全文说明见[源码分析](../docs/02-源码阅读与公式对应.md)。这是对原始实现的注释，不是用来覆盖 `src/` 的补丁。附录可交付注释清单和生成器，避免再次分发上游代码与数据。
