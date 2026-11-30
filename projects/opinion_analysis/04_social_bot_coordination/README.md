# 视频号样本中的账号行为与重复共同发布

第 11 讲「网络水军和识别」课程实践。**作业可行，但可验证的目标是发现样本内的行为与协同线索，不是判定账号身份。** KMeans 回答“发布方式像谁”；共同发布图回答“在不同内容上反复与谁一起出现”。一个低频账号可能无法参加前者，却能给后者提供证据。

**交给老师：本机 `report/课程作业报告.html`，不必打包整个项目。** 双击即可离线查看四类 KMeans 行为画像、孤立森林的分数分布，以及六个候选账号的 44 条发布见证。点击共发矩阵中的秒数可回到对应帖子；也可按账号、文案、关键词或 Sheet1 行号查找并展开原始「简介」。账号用代号表示；保留原句和精确时间用于课堂核对，不等于不可追溯的匿名。

**Git 与课程交付是两件事。** `report/` 和 `docs/` 仅保存在本地，不随 Git 分发。首轮画像、二轮核读及另行封存的 120 篇盲测见本机 `docs/`；盲测预测不用于本报告。交付流程不读 `.env`、不调用 Jev 或 NLI，也不需要模型文件。

## 独立扩展：语义嵌入检索

`report/Embedding-3对照实验.html` 是单独的本地附件，不覆盖已提交报告。以 8,027 种建图正文为同一检索库，对照字符 TF-IDF 与智谱 `embedding-3` 的 Top-20；核对已知正反例，等预算抽查 36 个查询的两路首选，最后仅按核读通过的固定代表重建 30/60 分钟事件。`reviews/embedding_pairs.csv` 是本轮助手核读台账，不是真实账号标签。

实测：6 个已知变体找回固定代表的 Top-20 命中为字面 4/6、嵌入 3/6；36 个新查询各方法首选被判同稿的为 18/36、19/36。两路合计核读 60 个不同文案对，接受 28 对；合并后 60 分钟曾相遇的账号对从 690 增至 717，但核实的重复关系仍是原 22 对，优先候选不变。向量检索提供补充，不宜把高分直接当同稿。

以下在项目目录执行，需要已生成的 `outputs/baseline/round1`、`outputs/review/round2-verified` 及 `outputs/model-figures/tables`。本地 `.env` 中的 `GLM_EMBEDDING` 仅用于获准的付费请求，不写入缓存和报告。

```powershell
uv sync --locked
uv run python -m coordination.embedding           # 离线预检；缓存齐全时重新组装，不重复付费
uv run python -m coordination.embedding --send    # 仅在许可全量外发建图正文时执行
uv run python -m coordination.embedding_analysis  # 两种方法分块精确检索；写入方法与分数隐藏的核读清单
uv run python -m coordination.embedding_effect    # 校验核读台账、重切事件、生成独立报告
```

只发送标准化正文，遮蔽明显联系方式、链接、提及等，不发送作者列、账号代号和时间；自由文本不保证完全匿名。批次按模型、维度和实际输入内容寻址，成功后原子缓存，失败可续跑。输入、向量、推荐、`graphs/` 四臂图及 Markdown 结果均在被忽略的 `outputs/embedding_experiment/`。重新在线获取的托管模型可能变化；核读清单不符时应重新核读，而不是沿用旧结论。个体孤立森林和“同一账号字面同文重发”规则不使用嵌入。

## 复现课程报告

全新检出需另备原始工作簿；最后的排版还需要原本的 `report/课程作业报告.md` 和 `report/汇报提纲.md`（含核读校验标记的正文请在本地备份）。从本项目目录执行；如果前两轮已存在，直接运行最后一步并选一个**新**输出目录：

```powershell
uv sync --locked
uv run python -m coordination.baseline --output outputs/baseline/round1
uv run python -m coordination.review --baseline outputs/baseline/round1 --output outputs/review/round2-verified
uv run python -m coordination.submission --output outputs/model-figures
```

最后一步在新的 `--output` 内计算，再把匿名成品发布到 `report/`（可用 `--report-dir` 指定其他交付目录）。正文维护在 `report/课程作业报告.md`；HTML 版式和交互源码在 `coordination/web/`。构建会核对统计、候选 CSV，以及这 44 行的原始文案和规范化正文指纹；变化时先复核解释和展示范围，再更新摘要。CSS、脚本、图表和入选记录全部内嵌，不需要服务端、外部字体、Pandoc 或 PDF 生成器。旧 PDF 为上一轮静态稿，不再更新。

`--output` 下的 `tables/` 和 `manifest.json` 用于本地复核，**不要把整个运行目录打包外发**。`tables/direct_60_pairs.csv` 中的事件可在 `direct_60_evidence.parquet` 查到双方时间与原行；`private_case_cards.jsonl` 含文案，不在 `report/`。`reviews/burst_scope.csv` 记录个体异常筛选命中批次的主题回查，不改变群体图的直接讨论分母。

## 先核对输入

从仓库根目录运行：

```powershell
cd projects/opinion_analysis/04_social_bot_coordination
uv sync --locked
uv run python -m coordination.audit
```

默认只读仓库根目录下的 `references/农夫山泉 视频号样本.xlsx`（`Sheet1`），不修改或复制工作簿。若文件放在别处，使用 `uv run python -m coordination.audit --input "路径/样本.xlsx"`。控制台和 `outputs/input_audit.json` 给出同一份聚合统计及输入 SHA-256，不含昵称、原文或账号排名。新检出没有 `references/` 是正常的；没有私有工作簿也可运行下面的测试。

```powershell
uv run python -m unittest discover -s tests -v
uv run python -m ty check
```

## 运行首轮分析

```powershell
uv run python -m coordination.baseline
```

每次写入新的 `outputs/baseline/<时间戳>/`，命令结束时打印位置。可用 `--input` 指定工作簿、`--config` 指定替代 `baseline.toml`、`--output` 指定**尚不存在**的运行目录。本次记录在 `outputs/baseline/round1/`。`coordination/` 按记录清洗、个人行为与共同事件分模块，`tests/` 不需要私有数据。输出、原始数据、可选权重与 `.venv/` 均不入库；默认依赖不含深度学习框架。

| 想核对什么 | 从运行目录打开 |
| --- | --- |
| 每一步剩多少？ | `coverage.csv`；三类相关性按记录互斥，两个分析分支**不能相加**。`relevance_reasons.csv` 按理由细分。 |
| 规则漏掉了谁？ | `relevance_review.jsonl`：按日期、正文长度、规则理由分层的本地核读样本。`posts.parquet` 含原文、昵称、代号与 Excel 行号，**勿外发**。 |
| 账号分组怎样解释？ | `cluster_profiles.svg` 为组内标准化特征中位数，`cluster_medians.csv` 为原单位中位数；`cluster_examples.csv` 每组取最接近中心的账号。子集不足时不生成分组图表。 |
| 怎样查一条边？ | 先看 `w60/repeat_witnesses.jsonl`：同一 `u,v` 下有模板、正文、双方首发时间和 `row_u,row_v`（**Sheet1 物理行，不是“序号”**）。`event_members.parquet` 保留同一事件内全部原行。 |
| 换窗口还成立吗？ | `w30/`、`w60/` 各有 `events`、`event_members`、`edges`、`edge_evidence`、`communities` 五张 Parquet 表；有重复边时另画 `largest_component.svg`，边上数字为不同精确正文数。 |
| 怎样复现？ | `manifest.json` 含输入与依赖锁校验值、实际门槛、种子、分组指标和各窗口图规模。模板、事件与账号代号只在同一输入和配置下解释。 |

## 运行二轮核验

已有首轮输出时，从本项目目录执行（`--output` 必须为新目录）：

```powershell
uv run python -m coordination.review --baseline outputs/baseline/round1 --output "outputs/review/check-$(Get-Date -Format yyyyMMdd-HHmmss)"
```

新环境先用同一工作簿执行 `uv run python -m coordination.baseline --output outputs/baseline/round1`。`reviews/` 保存核读理由、原行锚点及校验值，不含原文或真实昵称。程序读取首轮产物，检查首轮记录的工作簿校验值、待核模板覆盖和核读正文指纹，不把旧判断移用于别的样本。二轮图中范围外的精确模板保持不变。`pair_review.csv` 区分保留／失去／新增的重复边，`support` 区分可辨认的两份文案、待定组合、含范围外未核文本或不再重复；不把“尚未判定”等同于否定证据。未知样本核读不更改首轮相关性或行为分组。

## 可行性与实施顺序

**数据有入口，但不能把 11 万条都当作建模样本。** 本机复核：原始 111,101 条，排除序号后按其余六列精确去重，保留 110,632 条；原始 56,663 个昵称中有 42,481 个仅出现一次，15,117 条记录缺简介。观测跨 2024-02-25 至 2024-03-14；昵称是代理键而非稳定账号 ID，时间也未经时区确认。方案举的同一超市文案确有 76 条、60 个昵称，不足一小时内最多有 10 个不同昵称。这验证了**一次共同发布现象**，还没有验证同一批账号会在另一篇文案上相遇。

| 阶段 | 建议做法 | 继续或收束的条件 |
| --- | --- | --- |
| 1. 建立无模型基线 | 保留原行号；分开正文和标签；以规则标记相关、不相关、无法判断，按日期和长度抽查，不从点赞排序的表头抽样。分别统计相关记录、可建模昵称、可建图记录。 | 去重后至少 10 条记录的昵称有 952 个，**尚未筛相关性和可比较正文**。在相关视图按“≥10 条且 ≥5 条可比较正文”重算；不足约 100 个时再评估 5/3 口径，仍少则只做描述。 |
| 2. 分别建行为表与事件表 | 个人特征不混入图度数，标准化后比较 KMeans 的 k=3/4/5。另一条线使用所有正文可比较、时间有效的相关记录：先按精确正文分组，以最早未分配记录为起点切 60 分钟窗口，事件内账号只计一次。 | 聚类检查是否只在区分发帖量。每个候选事件先保存模板、参与账号、时间与原行号，再考虑投影；不以一次热门转载建强关系。 |
| 3. 核对跨模板关系 | 大事件的账号对数是 $n(n-1)/2$，先看事件规模再投影；边权每次加 $1/(n-1)$。主图要求同一对账号在至少两种不同模板上共同发布。回查微小改写是否应算同一模板，并比较 30/60 分钟窗口。 | 权重能降低热门事件的贡献，却不能证明非偶然。主图若仅有二三元组，直接报告小群体和证据；有较大结构才用加权 Louvain。正规转载或共同响应热点是必要的对照解释。 |
| 4. 按证据增加模型 | 精确匹配若漏掉明显改写，先在唯一正文上用 BGE 取近邻，抽查 20–30 对，特别检查否定、品牌互换和通用标签，再决定是否合并。NLI 只辅助难判文案。 | 不建全量两两相似矩阵，不用语义相似直接连账号。Node2Vec 仅在同一主图有足够大的连通分量时本地训练（例如 ≥20 个节点）；它重新表达既有边，不能独立验证这些边。 |

**后续优先项：**独立复判待定文案，另抽样验证有实体但缺语境词的正文，再决定是否扩大语义候选。行为记录不足是“未评分”，不是零异常；对外展示用账号代号，不公开昵称映射。

完整原方案在本地 `references/社交机器人检测作业-账号行为聚类-协同社群与 Node2Vec 技术路线.md`。第二阶段的模型来源、固定版本、校验值及操作指令见本地 `docs/models.md`。
