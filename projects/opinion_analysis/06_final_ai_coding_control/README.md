# 提速与放权：AI 编程技术社区中的评价框架与观点交锋

《大数据与舆论分析导论》期末研究项目（B 类实证分析，最终交付标准学术论文 PDF）。

以 Hacker News 2025—2026 年的讨论为主，研究发言者如何评价 AI 编程的效率、界定人的核验责任，以及认知债等关切如何随时间和对话变化。

- **写论文先读**：[论文主线与核心洞察](docs/06-论文主线与核心洞察.md) · [末期补样、参与结构与对话检验](docs/07-补样与参与结构及对话检验.md)
- **当前研究计划**：[研究问题、分析设计与 60 串预研清单](docs/02-研究计划.md)
- **定库结果**：[三尺度实验与试读发现](docs/03-样本定库与三尺度实验.md) · [样本清单](docs/样本清单.csv)
- **语义实验**：[三尺度实测、模型核验与论文取舍](docs/05-语义判读与三尺度结果.md) · 本地总图 `outputs/semantic/overview.svg`
- **可选人工核验**：[盲核手册](docs/04-盲核手册.md)。本轮使用分离视图的多模型复判，没有人工金标准。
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

### 采集与抽样

在项目根目录依次执行。以下三条命令只有第一条联网，使用公开的 HN 官方接口和 Algolia，不需要模型、密钥或 GPU。

```powershell
uv run python -m ai_coding_control.hn
uv run python -m ai_coding_control.corpus
uv run python -m ai_coding_control.review
```

1. `hn` 按清单抓取 60 个主串和 3 个专题串。`data/hn.sqlite` 按来源与 ID 缓存，可中断续取；重跑不会刷新已取记录。要另取新快照，给 `hn` 和 `corpus` 指定相同的新 `--cache` 路径。缓存含公开账号名，仅供本地核对。
2. `corpus` 离线生成 `data/hn/{stories,comments,replies}.parquet`。`outputs/hn/` 下的 `threads.csv`、`coverage.csv`、`summary.json`、`term_rates.csv` 分别记录逐串计数、节点差异、结构统计和术语基线。换快照时可用 `--data`、`--output` 另存。
3. `review` 从 `--data` 读取，写入 `--output`（默认 `outputs/review/`）。盲核者只看 `review.html`，不看 `key.json` 和 `development.json`。先导出作答进度再切换批次；JSON 答案保存在本地，不提交 Git。

### 语义实验

已保留 `outputs/semantic/` 下的判读表时，只需运行末两条。需要从 `data/semantic/` 的本地响应缓存重建时，依次运行全部命令。默认离线，缺缓存会停下，**不会自动续费调用**。

```powershell
uv run python -m ai_coding_control.inference all
uv run python -m ai_coding_control.inference blind --model gpt-6.2-sol --size 8
uv run python -m ai_coding_control.inference evidence --model gpt-6.2-sol --size 20
uv run python -m ai_coding_control.inference speed --model gpt-6.2-sol
uv run python -m ai_coding_control.verify blind
uv run python -m ai_coding_control.verify positive
uv run python -m ai_coding_control.verify returns
uv run python -m ai_coding_control.verify replies
uv run python -m ai_coding_control.results
uv run python -m ai_coding_control.figure
```

仅当确实要发出付费请求时，在本地 `data/.env` 设置 `ZHIZZ`，对需要补齐的 `inference` / `verify` 命令追加 `--online`。两个程序均通过 `https://api.zhizengzeng.com/v1` 发送遮蔽后的公开文本。首次可先跑 `inference gate --online` 和 `verify gate --online`（各自保留模块名前缀）。更换模型、文本、提示或批大小会改变缓存键；`--workers` 仅影响并发。更换样本后必须重新生成判读表，不能混用旧结果。

`outputs/semantic/tables/` 中 `authority.csv`、`speed_check.csv` 为提效与授权对照，`periods.csv`、`cohort.csv` 为跨期与同号对照，`responses.csv`、`contrasts.csv` 为返回率及条件补充率，`audit.csv` 为留出样本的一致性。`coded.parquet` 按评论 ID、`dialogues.parquet` 按乙回复 ID 回查。数据、缓存和图表均不提交 Git。

### 补充实验

先完成原 60 串实验。补样使用独立的 `data/agent_supplement.sqlite` 和 `outputs/supplement/`，不改变主样本。已有补样缓存时按下列命令离线重放；只有抓取缺失的公开数据时给 `prepare` 追加 `--online`，只有批准付费补判时才给 `comment`、`evidence` 或 `reserve` 追加 `--online`。`comment` 和 `evidence` 仅处理新增 48 串；`reserve` 对原样本 91 组往返另做双句取证。

```powershell
uv run python -m ai_coding_control.supplement prepare
uv run python -m ai_coding_control.supplement comment
uv run python -m ai_coding_control.supplement evidence
uv run python -m ai_coding_control.supplement reserve
uv run python -m ai_coding_control.participation
uv run python -m ai_coding_control.dialogue
uv run python -m ai_coding_control.supplement_figure
```

`participation` 使用末期 53 个智能体候选串检验场景和参与选择。`dialogue` 只用原 60 串，单独运行即可复算提效首评追踪与配对排序。最后一条合并绘图，输出 `outputs/supplement/overview.svg` 和 `overview.png`。

## 目录约定

```text
06_final_ai_coding_control/
├── docs/
│   ├── 01-初始思路.md              # 原始选题与备选方向
│   ├── 02-研究计划.md              # 预研结果、研究设计与论文结构
│   ├── 03-样本定库与三尺度实验.md    # 数据口径、结构与术语实测
│   ├── 04-盲核手册.md              # 评论与往返对话的判据
│   ├── 05-语义判读与三尺度结果.md    # 模型判读、核验与实证结果
│   ├── 06-论文主线与核心洞察.md      # 正文逻辑、证据与课程联系
│   ├── 07-补样与参与结构及对话检验.md # 补充方法与实测
│   ├── 末期智能体标题分组.csv        # 末期 53 串的标题分组
│   └── 样本清单.csv                 # 编号、时期、标题组与候选串数
├── src/
│   └── ai_coding_control/          # 采集、语义判读、核验、统计与绘图
├── tests/                          # 单元测试（默认不依赖私有或未入库原始数据）
├── data/                           # 本地原始与清洗后 Parquet 数据（Git 忽略）
├── outputs/                        # 统计结果表与缓存（Git 忽略）
└── paper/                          # 期末论文文稿、矢量图表与 BibTeX 文献库
```
