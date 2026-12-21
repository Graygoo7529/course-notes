# 06 · 自然语言引导的可编辑人像画室

《深度学习应用》期末项目第二阶段。课程主标题为**基于多模型融合的高质量人脸素描生成系统**。本阶段研究：一次生成之后，用户能否用下一句话继续修改同一幅画？

**Learning to Draw 是算法核心**：结构生成、语义引导的媒介起稿、扩散融合、笔画学习与可撤销渲染。Learning to Design 和 Learning to Evaluate 是配套应用创新：把要求翻译成可核对的设计，再用画面与版本检查反馈。商用语言模型只给文字建议，不负责绘画；全程可以离线使用。

> “先画一层排线。再加 20 笔，别加粗。现在只把这层画细 35%，间距不变，别动眼睛。”

SD / Inpainting 给出的是图像，不是一摞带编号的线。只有把某部分画面构造成独立的绘画元素，并保留去掉这些元素后的底层，才能可靠地缩细已有线条。项目优先让**素描可编辑、三种媒介一眼可辨、中文要求在生成时生效**，不以一次性还原所有画师笔触为前提。

> **对于结构性的要求，用结构草稿表达；对于材质性的要求，用明暗、色彩和纹理表达；对于精确的绘画要求，用显式笔画表达。**

**期末范围：一句话先给一份可核对的设计，确认后能在同一作品上继续改。** [05](../05_final_face_sketch_synthesis/README.md) 负责配对训练与同口径比较，`06` 负责可编辑演示和研究消融。先读[分层架构](docs/01-系统表示与架构.md#期末架构)和[交付顺序](docs/03-执行计划与可行性.md#当前进度和下一步)。生成多样性用扩散种子测，不要求同一句话生成多套结构。

**写报告**看[论文与整体架构](../07_final_submission/report/报告.md)，[第 28 章](docs/28-从实验到期末报告.md)保留早期论证材料；**接前端**从[第 27 章 · 单人画室接口与验收](docs/27-纸上画室前端实施指导.md)开始。

- **稳定演示**：[中文起稿](#从一句中文开始) → 规则新增笔层 → `say` 预览 → 确认、重开与撤销。`say` 不换发型、不重画旧位图。
- **研究演示**：[一份设计到可改笔层](docs/20-从一个设计到可撤销的一笔.md#5-离线试画) → `StructureNet` → `Brush` → 独立草稿工程。可选用已核对的语言回放或本地语法；不用在线密钥也能试画。两条演示共用同一个 `Studio`，不是两套编辑器。

## 阅读路线

| 文档 | 解决的问题 |
|---|---|
| [00 · 从照片到一幅可以继续修改的画](docs/00-从照片到可继续修改的画.md) | 三分钟读懂方案、分层设计和当前实验，适合导入 Notion |
| [01 · 系统表示与架构](docs/01-系统表示与架构.md) | 画师思考过程、四项创新层次图、绘画编译器、计划与作品之间的结构草稿、会话与作品的数学模型 |
| [02 · 重绘之后如何改线宽](docs/02-重绘之后如何改线宽.md) | 为什么只叠线不够？两项实测、四种图层能力、StrokeNet 如何训练 |
| [03 · 执行计划与可行性](docs/03-执行计划与可行性.md) | 从旧工程独立、模块接口、按依赖实施、工时和显存预算、何时降级、答辩走查 |
| [04 · 实验方案与验收](docs/04-实验方案与验收.md) | 数据隔离、对照与消融、评价公式、硬约束、失败记录、课程评分和提交清单 |
| [05 · 首条可编辑笔层](docs/05-首条可编辑笔层.md) | M0～M2 首个实现、职责链边界、手工掩膜、分支复现命令与实测 |
| [06 · 实时相机与定格](docs/06-实时相机与定格.md) | 相机、推荐气泡、四种实时预览、强对照发丝、浏览器验收与集成边界 |
| [07 · StrokeNet 与编辑监督](docs/07-StrokeNet与编辑监督.md) | E3 合成训练、等权重对照、未见倍率、固定选笔的逐图拟合与发束失败例 |
| [08 · 底色与笔画解耦](docs/08-底色与笔画解耦.md) | E3.2 明暗分层、单笔墨量、延后选笔、等笔数对照及旧发束复核 |
| [09 · 生成、定位与编辑联验](docs/09-生成定位与编辑联验.md) | M3～M5：19 人三路结构稿、画种因素实验、自动发区、中文指令和跨人物笔层诊断 |
| [10 · 中文起稿与分层修改](docs/10-中文起稿与分层修改.md) | 六种配方、背景与发丝组合修改、同笔层路径连接对照 |
| [11 · 换个说法还能听懂吗](docs/11-换个说法还能听懂吗.md) | M4：两组中文开发题，规则、LLM 与 Decisions 的对照、单句反例及离线回放 |
| [12 · 从加笔到改发型](docs/12-从加笔到改发型.md) | 105 份作品的局部变化范围诊断，区分排线、发量、高光与发型重绘 |
| [13 · 先设计发束，再决定怎样画](docs/13-先设计发束再决定怎样画.md) | 可撤销的局部材质、两档效果、三种媒介及长发与波浪重绘对照 |
| [14 · 画稿里的形与线](docs/14-画稿里的形与线.md) | 自动侧发、同提示词变形、StrokeNet 四组重训、变宽变墨和离线图册 |
| [15 · 从局部笔画到整幅画](docs/15-从局部笔画到整幅画.md) | 背景与发束四图对照、留白的反例、成图与变化量监督、学习型笔层的接入条件 |
| [16 · 一句话，先改变草稿](docs/16-一句话先改变草稿.md) | 五列视觉 IR 图例、中文指定发尾与起弯位置、七组同提示词推理、双色漫画海报 |
| [17 · 两张草稿与一个耳旁缺口](docs/17-两张草稿与一个耳旁缺口.md) | 区分 cGAN 初稿与目标草稿；本地回查锁区冲突；开放意图规划与 Jev 评图方案 |
| [18 · 设计、绘画与评审](docs/18-设计绘画与评审.md) | 三组等步数 GAN 对照、开放规划与检验题、离线候选排序、文本条件结构模型的训练方案 |
| [19 · 一句不要大波浪](docs/19-一句不要大波浪.md) | 中文 FiLM 结构网络、条件 GAN、正向可微画笔、本地 Qwen 读出和否定句反例 |
| [20 · 从一个设计到可撤销的一笔](docs/20-从一个设计到可撤销的一笔.md) | 真实画稿方向学习、48 句规划与独立核对、用量核算、105 次预测笔层的编辑验证 |
| [21 · 画风与下一笔](docs/21-画风与下一笔.md) | 四种彩稿的可编辑性复核；本地后端设计草案，区分读懂要求、生成候选和确认写入 |
| [22 · 从定格到下一句话](docs/22-从定格到下一句话.md) | S1/S3 实现：单人照片、语言控制起稿、可解释试画、跨媒介对照、失败与复现 |
| [23 · 八种画法与单项控制](docs/23-八种画法与单项控制.md) | 选配方、自定双色和纹理、核对起稿与成图，区分能控制的整体效果和不稳定的细节 |
| [24 · 从一句意境到可核对的修改](docs/24-从一句意境到可核对的修改.md) | S4 本地双路提案、设计修订、画面反馈与期末报告图组 |
| [25 · 同一个画师，三位设计顾问](docs/25-同一个画师三位设计顾问.md) | OpenAI、Gemini、本地顾问同题对照，独立核意与局部减纹理的范围反例 |
| [26 · 眼周结构与漫画背景](docs/26-眼周结构与漫画背景.md) | S5 双强度精修、网点相位证据、区域核对与可复现实验 |
| [27 · 纸上画室前端实施指导](docs/27-纸上画室前端实施指导.md) | 本机服务、模型选择、界面、交互状态、HTTP 契约与联调验收 |
| [28 · 从实验到期末报告](docs/28-从实验到期末报告.md) | 跨工程证据索引、两处算法反例、图表与课程交付检查 |

## 当前主线：从照片到可编辑画稿

`06` 自己执行推理，不导入旧工程代码。`--subject` 只接受已登记的 CUHK 验证人物；`--photo` 单独处理本地单人照片或定格原帧，不进入课程评测。Windows x64、Python 3.12。在本目录运行，起稿须用新目录。

### S5 本机后端

```powershell
uv sync --locked --extra api --extra media
uv run --locked --extra api --extra media python -m portrait_studio.api --web
```

`127.0.0.1:8765` 单机单进程，作品存入 `outputs/studio`。`/studio/` 目前挂载旧相机预览，**未接入深度生成**；后端接口需 `X-Portrait-Studio: 1`。见[前端实施指导](docs/27-纸上画室前端实施指导.md)。`paint --protect-structure` 可为未戴镜正面素描选择两次精修；双色满底网点漫画可在 `Workshop.paper_review` 核对补充范围，原范围不自动扩大。算法和离线交互样机导出见[第 26 章](docs/26-眼周结构与漫画背景.md)。

### 描述意境或修订设计

`design` 是**只读提案**，不会取景、画图或确认作品。明确的画法和修订不需要模型；自由描述的氛围可用已登记的本地 Qwen3 与 BGE 分析。仅首次缺少模型时手动运行下载脚本，推理不调用外部服务。`--previous` 传上次已核对的完整 `command`，不是图片或聊天记录。

```powershell
uv sync --locked --extra media
uv run --locked --extra media python scripts/get_structure_models.py qwen bge
$idea = "我想要一张像秋天傍晚一样安静的画，有一点怀旧，不要太鲜艳，最好让人第一眼看到的是人物，而不是背景。"
$a = uv run --locked --extra media python -m portrait_studio . design --models checkpoints $idea | ConvertFrom-Json
if ($LASTEXITCODE -or $a.status -ne "proposal") { throw $a.message }
$a | ConvertTo-Json -Depth 6
# 看过设计后再决定是否修改
$b = uv run python -m portrait_studio . design --previous $a.command "不要紫色，换成偏绿色的，其他不变" | ConvertFrom-Json
$b
```

`changed` 只指**设计参数**。检查 `status`、明确条件、建议和分歧后，可将认可的 `$b.command` 用作下节的 `$text`。若要求原画人物不动，应打开已有作品用 `feedback --base 0` 查看试画建议，再用 `guide` 预览，例如 `背景轻染薄荷绿，人物不动，眼睛不要动`。`--base` 传当前已确认版本。见 [S4 实验与边界](docs/24-从一句意境到可核对的修改.md)。

### 可选的商用文字顾问

`design --cloud` 可选 `openai`、`gemini`、`deepseek`，与本地 `--models` 互斥。可另选 `--decision openai`、`--decision gemini` 或 `--decision jev` 独立读句，不指定就只做本地校验。**仅在同意发送这句话和画法选项、可能计费时使用**，不要输入个人信息。按所选服务在当前进程提供 `OPENAI_API_KEY`、`GEMINI_API_KEY`、`DEEPSEEK_API_KEY` 或 `JEV_API_KEY`。程序不搜索密钥文件，不发送照片、作品路径或历史对话，不自动重试或切换服务。明确配方、已有设计的参数修订、已识别的冲突仍在本地处理。新增 DeepSeek、Google Decisions 与 JEV 仅测过模拟响应。下面选一行即可，不要求两者都调用。

```powershell
$OutputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$env:PYTHONUTF8 = "1"
uv run python -m portrait_studio . design --cloud openai "像一本晒褪色的旧旅行日记，纸边还透着午后的光，画面留点呼吸感"
uv run python -m portrait_studio . design --cloud gemini "清晨的海面还有寒意"
```

`status=proposal` 表示建议可编译，`rationale` 是顾问给出的设计理由，不是视觉检查结论。先核对 `command`，再选择 `sketch` 或 `paint`。`status=clarify` 请补充要求。若只想减弱旧画的网点，不换底色、不重画人物，可用 `guide --base 0 "背景安静一点，人物不动，眼睛不要动"`；只处理当前可写背景，已有背景效果时不会覆盖。详见 [25 的口径与复现](docs/25-同一个画师三位设计顾问.md#5-复现)。

### 选择画法再调一项

用 `styles` 看本地目录，或从「晨雾素描、炭笔素描、花信水彩、雨林水彩、暮色水彩、复古彩漫、霓虹漫画、晴空漫画」中选一种。每种都是基础画法加默认参数，后续分句只覆盖明确指定的项。`styles` 与 `suggest --new` 不读取照片、不调用 GPU。

```powershell
uv run python -m portrait_studio . styles
$text = "暮色水彩，靛蓝配杏黄，颜色淡一点，突出人物"
uv run python -m portrait_studio outputs/my-look suggest --new $text
```

备好下节的本地模型后，可只看 `initial.png` 再决定是否生成。`sketch` 不加载 SD、不生成局部笔层或作品包。它与 `paint` 都从原帧开始，请使用两个不同的新目录。

```powershell
$src = @("--subject","f1-014-01","--baseline","../05_final_face_sketch_synthesis","--parser","../04_unet_face_cartoon/models/unet/model.pth")
uv run --locked --extra media python -m portrait_studio outputs/my-draft sketch @src $text
uv run --locked --extra media python -m portrait_studio outputs/my-look paint @src $text
```

已有作品要锁住人物时仍用 `guide` 局部改背景，不用新配方重生成。完整选项、过滤分母与[离线图册导出](docs/23-八种画法与单项控制.md#5-复现)见第 23 章。图册只回放已有实验，自定义组合请复制指令到本地运行。

### 本地照片与中文设计

先备好 [09 的生成及解析权重](docs/09-生成定位与编辑联验.md#4-复现与边界)。以下用 `04` 已下载的公开样例；也可替换为自己有权使用的单人正脸。先用 `suggest` 读计划，`paint` 才执行。模型不上传照片，不需要 API 密钥。

```powershell
uv sync --locked --extra media
uv run --locked --extra media python scripts/prepare_detector.py
$p = "outputs/my-autumn"
$text = "层次水彩，秋日暖调，多留白"
uv run python -m portrait_studio $p suggest --new $text
uv run --locked --extra media python -m portrait_studio $p paint --photo ../04_unet_face_cartoon/data/public/eileen_collins.jpg --baseline ../05_final_face_sketch_synthesis --parser ../04_unet_face_cartoon/models/unet/model.pth $text
```

检查 `filtered`，被过滤不建作品，不自动重抽。成功后看 `base.png` 与 `regions.png`。以下命令只需核心依赖：

```powershell
uv run python -m portrait_studio $p capabilities
$r = uv run python -m portrait_studio $p guide --base 0 "头发画80笔，眼睛不要动" | ConvertFrom-Json
$r
# 仅在 status 为 preview 且已看过 preview.png 和 diff.png、同意修改时执行：
# uv run python -m portrait_studio $p confirm $r.candidate.id
```

`guide` 可能返回 `clarify`（补充要求）或 `refused`（无法执行）。气泡候选均从当前已确认版实际试画，不替你选择。`冷色调 / 暖色调` 和 `多留白 / 铺满底色` 只用于水彩、漫画新作；要保留旧画人物，请用 `背景偏冷一点，人物不动` 等局部指令。真实结果、过滤分母和 Python 接口见 [22](docs/22-从定格到下一句话.md)。

### 从一句中文开始

`paint` 从原始验证照片生成一张独立新作，需 CUDA 和 [09 的本地权重](docs/09-生成定位与编辑联验.md)。换画种用新目录；`say` 只改当前作品，之后无需模型。画种可用“铅笔素描、柔和素描、透明水彩、层次水彩、彩色漫画、高对比漫画”。中文由本地受限语法解析，不是在线模型。

```powershell
uv sync --locked --extra media
$p = "outputs/my-wash"
$src = "../05_final_face_sketch_synthesis"
$parser = "../04_unet_face_cartoon/models/unet/model.pth"
$r = uv run --locked --extra media python -m portrait_studio $p paint --baseline $src --parser $parser --subject m-061-01 "画一张层次水彩，背景偏暖一点，头发画八十笔，再轻一点，眼睛不要动" | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $r.filtered -or !$r.pending) { throw "未生成可确认的候选" }
```

核对 `base.png`、`regions.png`、`preview.png` 和 `diff.png`。全局生成不保证原照片五官不变，保护范围是**新底稿上的局部编辑**。同一句中的多项修改只产生一次预览。满意后才执行：

```powershell
uv run python -m portrait_studio $p confirm $r.pending.id
$c = uv run python -m portrait_studio $p say --base 1 "头发再加二十笔，别变粗，背景不变" | ConvertFrom-Json
# 再次检查预览；也可以 cancel $c.id
uv run python -m portrait_studio $p confirm $c.id
uv run python -m portrait_studio $p say --base 2 "把这些发丝画细百分之三十五，位置和间距别变，恢复原背景"
```

只指定画种时工程停在 V0、没有待确认的局部修改。用 `say --base 0 "头发画80笔"` 先建立笔层，再加笔或改宽。旧作品没有背景掩膜时不能做背景编辑。

### 改头发的画法，不换整张画

不需要先建笔层。`say` 只生成一个候选，再次预览会替换未确认的候选。用 `status` 查当前已确认版本，下面以 V1 为例：

```powershell
uv run python -m portrait_studio $p say --base 1 "头发稍微有层次，背景不变"
# 先看 preview.png，再比较明显档
$v = uv run python -m portrait_studio $p say --base 1 "头发更有层次，眼睛不要动" | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw "请核对选区和指令" }
# 确认第二张预览后才运行
uv run python -m portrait_studio $p confirm $v.id
```

“头发密一点”现在是发区内的轻度补暗，**不再固定加 20 笔**。需要旧行为请说“头发的排线密一点”或“头发加20笔”。可选“头发更浓密”“给头发加高光”“只把头发画成水彩罩染”“头发用铅笔排线”“头发用漫画分色”“给头发加金色反光”。“去掉发束效果”只清除该材质层，保留背景与独立笔画。每次选择一个材质效果，新效果替换旧效果，不累加。新功能由本地规则解析，在线模型不代选材质。

长发、卷发涉及新轮廓，**不在 `say` 中执行**。先看 [13 的手工轮廓](docs/13-先设计发束再决定怎样画.md#4-复现) 和 [14 的自动侧发提案](docs/14-画稿里的形与线.md#4-复现与看图)。后者可只生成草稿和允许区，也可生成独立的验证副本。已有副本可按上面的命令继续试画，先查 `status`；两侧可改，头顶中央仍保留，原工程不变。

想试“两侧头发留到下巴，耳下开始明显波浪”，按 [16 的单人命令](docs/16-一句话先改变草稿.md#5-复现与看图)用 `--guide` 和 `--drafts` 先看提案。七组实验可导出本机离线图册。

想让网络直接从中文预测轮廓与方向场，见 [19 的独立训练与试画](docs/19-一句不要大波浪.md#6-复现)。`paint_structure.py` 默认仅生成草稿和缩细对照；这条研究路线会误解否定，不接管作品命令。已有本机结果可打开 `outputs/experiments/atlas-19/index.html` 对比两条语言路线。

### 先问画室怎么理解（可选）

`suggest` 只返回建议，不写入作品、预览或确认。默认只走规则。显式加 `--online` 才允许对规则未识别的语句调用付费 OpenAI 服务。仅在本机进程环境配置 `OPENAI_API_KEY`，不要把密钥写进仓库；会发送**整句文本和简化图层状态**，不要输入私人信息。无需 GPU。

```powershell
# 新作：仅分析要求，不需要已有目录
uv run python -m portrait_studio outputs/next suggest --new --online "我想看清透、像水洗过的那种水彩"
# 局部：以已有作品当前确认的版本为准，例中为 V1
uv run python -m portrait_studio $p suggest --base 1 --online "背景刷成薄荷绿，头发上的排线添八笔"
```

核对 `command` 和 `plan` 后，手工把认可的规范说法交给 `paint` 或 `say`。例如 `uv run python -m portrait_studio $p say --base 1 "背景换成薄荷绿，头发加8笔"`。注意这才会生成预览，满意后再确认。遇到追问请明确要求，不要直接将服务输出拼成命令。

### 批量复现原有三路生成与定位比较

```powershell
uv sync --locked --extra media
$src = "../05_final_face_sketch_synthesis"
$parser = "../04_unet_face_cartoon/models/unet/model.pth"
uv run --locked --extra media python scripts/evaluate_portraits.py outputs/my-val19 --baseline $src --parser $parser --media factorial
uv run --locked --extra media python scripts/check_portraits.py outputs/my-val19 outputs/my-edits
```

完整对照需 CUDA 和 SD 1.5 本地资产。只做结构稿和发区检查可把第一条脚本的 `--media factorial` 换成 `--media off --count 1 --device cpu`。已有 S1 训练包时，完整对照的第二条脚本可加 `--strokes outputs/my-s1`。结果保存在 `run.json`、`checks.json` 和逐人目录。复现要求、过滤分母与验证边界见 [09](docs/09-生成定位与编辑联验.md)。

**中文短指令只预览，确认才落盘。** 第一条脚本生成的工程保留在 V0，第二条脚本在单独副本自动执行验证，不覆盖原工程。以下示例不需要 GPU：

```powershell
$p = "outputs/my-val19/f1-014-01/gan-studio"
$c = uv run python -m portrait_studio $p say --base 0 "头发画160笔排线" | ConvertFrom-Json
# 先看 $p/preview.png 和 $p/diff.png，满意才确认，也可用 cancel
uv run python -m portrait_studio $p confirm $c.id
uv run python -m portrait_studio $p say --base 1 "头发再加20笔，别变粗"
```

## 独立研究：笔画预测与编辑

让网络从灰度块预测笔画，而不是直接输出改宽后的图。实验比较普通重建、加倍重建和编辑监督；再冻结选笔，仅优化几何。只用合成数据即可运行。以下 `stroke` 可选依赖锁定 Windows x64 的 PyTorch 2.10.0+cu128；默认使用 CUDA，无 GPU 时给两条脚本都加 `--device cpu`，耗时会更长。每次运行请用新输出目录。

```powershell
uv sync --locked --extra stroke
uv run --locked --extra stroke python scripts/train_strokes.py outputs/my-s1
uv run --locked --extra stroke python scripts/evaluate_strokes.py outputs/my-s1 outputs/my-val --fit
```

训练命令加 `--steps 0` 可只做 8 块过拟合检查。完整实验打开 `outputs/my-val/metrics.json`、`comparison.png` 与 `fit-edit-42.png`。三种子合成验证中，编辑监督比加倍重建的变化量误差低约 2%，并非每个种子都赢。更明显的收益来自网络选笔后的几何拟合，但旧发束稿仍会断线、过度变亮。**实验不替换默认规则笔层**，也不需要启动相机。

加 `--response` 可在同一训练序列追加第四组“直接监督变化量”，旧训练包仍按三组评测。`evaluate_paths.py --scene-seed 4104` 比较独立短线、距离连接、切向连接、沿程变宽变墨与保留叠墨。详见 [14 的训练曲线和复现步骤](docs/14-画稿里的形与线.md#4-复现与看图)。

**继续做明暗分层实验**：复用上面的 S1 编辑组权重，无需再次训练。对照白底、局部均值、亮端分位数、可优化灰底与已知真底，再比较墨量和选笔策略。

```powershell
uv run --locked --extra stroke python scripts/evaluate_tone.py outputs/my-s1 outputs/my-tone
```

看 `outputs/my-tone/metrics.json` 和 `val-42/` 下的 `white.png`、`norm_ink.png`、`norm_budget.png`、`norm_soft.png`，每张从左到右是输入、去笔底色、重建、缩细 35%、真实底色、真实缩细目标。`--per-family 1 --steps 4` 仅用于检查流程，不可当成完整结果。

## 先体验实时相机

以下为独立原型。网页支持实时画面、有限中文短指令和定格快照。定格后可点「保存定格原帧 PNG」，再将文件交给上面的 `paint --photo`；「保存 PNG」仍只输出风格化预览。网页不直接调用 Python。Python 侧的 `say` 是严格匹配的离线基线，不是自由对话模型。

直接用浏览器打开 [web/index.html](web/index.html) 即可试示例或本地照片。推荐在本目录运行以下命令，然后访问 `http://127.0.0.1:8765/`，点「打开相机」并授权。只提供 `web/` 静态文件，按 `Ctrl+C` 停止服务。

```powershell
uv run python -m http.server 8765 --bind 127.0.0.1 --directory web
```

试试「换成素描，排线更密」「黑白木刻」「换成彩漫」「透明水彩」「强度 65%」。此处是 Canvas 全图风格化，不是逐帧 SD。点「定格」会停相机；只保留本页最近 8 个快照，离开前请另存 PNG。

## 五分钟内可做的验证

在本目录执行。使用独立的 Python 3.12、`uv.lock` 和 `.venv`；首次安装需要能取得锁定依赖，实验不联网、不需要人像、API 或模型。

```powershell
uv sync --locked
uv run python -m ty check
uv run python -m unittest discover -s tests -v
uv run python -m portrait_studio outputs/waves-demo demo
uv run python -m portrait_studio outputs/waves-demo status
```

打开 `outputs/waves-demo/comparison.png`。默认用合成波纹，故意让保护带横穿选区。`demo` 自动确认 V1（160 笔）、V2（加 20 笔）和 V3（宽度 ×0.65），然后重开、撤销、核验并切回 V3。再次运行要换新目录。已有 05 本地资产时，换为真实验证帧：

```powershell
uv run python -m portrait_studio outputs/hair-study demo --baseline ../05_final_face_sketch_synthesis
```

想看更明显的笔触变化，改用下面的强对照。它不覆盖已保存的旧实验。

```powershell
uv run python -m portrait_studio outputs/hair-bold demo --bold --baseline ../05_final_face_sketch_synthesis
```

可选的已知几何验证：

```powershell
uv run python probe.py --out outputs/width-demo
```

打开 `outputs/width-demo/comparison.png`。从左到右是原稿、替换笔层、错误地叠在原稿上。青线之间是保护带。`probe.json` 保存修改前后的真实中心线、宽度和像素检查。再次运行请换一个新目录。本例的中心线是人为给定的，用于验证编辑规则，不演示自动提取或中文解析。

## 与 05 的关系

- [05 · 多模型生成与矢量化](../05_final_face_sketch_synthesis/README.md) 保留原始训练和评测，作为对照，不在其上继续堆叠创作功能。当前核对版本为 `07a3858f173cbf25d2ff7c23ac8462fdca292288`。
- `06` 有独立环境和输出。合成验证和已保存工程的继续编辑无需 `04/05`。真实验证仅按指定路径只读加载数据和模型文件，旧训练入口仍在 `05`，不调用其 `.venv`。
- 不复制私人照片、模型、数据集和旧输出到 Git；大型文件、临时作品及 API 凭据均留在版本控制外。测试集在方案冻结前不参与开发。

**课程配对测试已完成**：[05 独立测试](../05_final_face_sketch_synthesis/docs/09-冻结方案与独立测试.md)仅检验 E0/E1。画室使用独立登记的权重与验证开发例，详见[四项创新证据](docs/01-系统表示与架构.md#期末报告的四项核心创新)。不因演示通过就把实验画笔设为默认。详见[阶段判据](docs/03-执行计划与可行性.md#当前进度和下一步)。
