# 07 · 深度学习应用期末交付

本项目维护论文《面向连续编辑的人脸素描生成：从条件结构场到可重绘笔层》、制图、答辩与交付副本。[05](../05_final_face_sketch_synthesis/README.md) 负责配对训练与生成，[06](../06_controllable_portrait_studio/README.md) 包含「纸上」画室前后端。第 5 节报告独立测试：38 人、608 次尝试，578 张有效，30 次过滤。第 6–8 节为开发验证与分析，[附录 C](report/报告.md#附录-c-纸上人像画室) 用录屏展示实际操作，不增加测试样本。

| 想做什么 | 入口 |
|---|---|
| 读论文 | [全文](report/报告.md) · [跨媒介计算图](report/architecture.svg) · [三项训练任务](report/fusion.svg) · [语言提案与读句](report/报告.md#61-语言提案与独立读句) · [图表与记录](#图表与记录) |
| 看局部罩染 | [如何着色](report/报告.md#35-发束高光与局部罩染) · [移除颜色后保留线宽](report/报告.md#66-跨媒介响应与局部罩染) · [侧发边界](report/报告.md#83-选区边界穿过发束时) |
| 查独立测试 | [冻结协议](guides/独立测试协议.md) · [执行记录与可用集](../05_final_face_sketch_synthesis/docs/09-冻结方案与独立测试.md) · [文件摘要](test-38.sha256) |
| 复现算法 | [05 配对训练与生成](guides/05.md) · [06 可控绘画实验](guides/06.md) · [数据与预处理](guides/数据与预处理.md) |
| 查资产 | [权重、外部来源与许可](guides/权重与许可.md) · [17 份登记自训权重](weights.sha256) |
| 排练 | [八分钟讲稿、三分钟短版和追问](demo/答辩.md) |
| 交接 | [课程提交前清单](#提交前清单) · [前端实施指导](../06_controllable_portrait_studio/docs/27-纸上画室前端实施指导.md) |

## 在本机制作副本

在此目录执行，使用 Git、uv 和 Python 3.12。Windows x64 制图使用系统已有的微软雅黑 `msyh.ttc`，不分发字体。算法有各自独立的环境，不装进本项目。

```powershell
uv sync --locked
uv run python -m ty check
uv run python -m unittest discover -s tests -v

# 代码版含画室前后端及测试，不需权重、实验输出或录屏
uv run --locked python -m scripts.prepare studio-code
uv run --locked python local/studio-code/verify.py

# 有本地实验资产且有权处理相应人像时：另起包含测试图的排练副本
uv run --locked python -m scripts.prepare paper-v6 --weights --portraits
uv run --locked python local/paper-v6/verify.py
```

名称必须是未使用的新目录名。已有 `paper-v6` 就换 `paper-v6-02`。脚本仅在 `local/` 下创建副本，制图时同步刷新 `report/figures/` 供源 Markdown 预览。两个位置都已忽略；克隆仓库能看到两幅 SVG 方法图，但不会得到人像、权重或生成结果。正式提交前不要用 `git add -f` 绕开规则。两个可选开关彼此独立：

- `--weights` 根据 `weights.sha256` 逐个复制并复核登记文件和加载所需的训练记录。只含自训资产，底座、解析器、感知模型等按说明从发布方获得。无自动下载。
- `--portraits` **包含训练、验证和独立测试的可识别人像及派生图**。需要 `05/outputs/{repro-21,gan-ablation-18,test-38}`、训练预览及 `06/outputs/{m345-val,m345-edits,compose-val,e3-validation,e3-tone-final,experiments}` 的相关记录和离线页。附录 C 还需仓库根目录下的 `references/演示视频.mp4`，只取六帧，不复制视频或音轨。仅从已有结果排图，不调用生成模型。缺记录时先用代码版，不得为补图重开测试。

若已有六配方工程和两组 `side-final-*`，仅缺 `glaze-29`，先在 `06` 目录运行 `uv run --locked python scripts/check_glaze.py outputs/compose-val outputs/experiments outputs/experiments/glaze-29`。此命令只在临时副本上编辑，另存逐图记录和图例；不依赖试排目录，也不重新扩散。已有记录不要覆盖。

导出以 Git 已登记的源文件列表和当前工作区内容为准。`code/06/web/` 与 FastAPI、`tests/test_api.py` 一起交付，按[画室说明](guides/06.md)启动，无需另建前端项目。只取指定源码、静态资源、实验记录和配置，不复制 `.env`、整棵 `outputs/`、用户作品或原始数据。两个 `requirements.txt` 分别从锁文件导出；该格式会将 CUDA 源作为全局额外索引，建议以 `uv sync --locked` 加相应 extras 安装。`SHA256SUMS` 记录本次导出的文件字节，不能代替冻结源码提交和分发审核。

```text
local/<名称>/
├─ README.md、verify.py、SHA256SUMS
├─ code/05/、code/06/          各含 README、源码、脚本、测试、requirements.txt 和 uv.lock
├─ data/README.md             唯一划分在 code/05/data/splits/
├─ WEIGHTS.md、weights.sha256
├─ weights/05/、weights/06/    --weights
├─ report/报告.md、*.svg、figures/    --portraits
├─ evidence/                  训练、验证、test-38 封存记录与画室实验
└─ demo/                      答辩稿、两个验证 HTML 回放、六组独立测试图
```

制图后在工程目录用 Pandoc 3.14 导出。确认正文图 1–23 和附录图 C1 均已生成；不要把旧图版目录直接打包。两种审阅稿分别排版，均保留公式与表格，页码不互相引用。使用未占用的文件名：

```powershell
uv run --locked python -m scripts.paper 论文-第六版.docx
uv run --locked python -m scripts.paper 论文-第六版.html
```

DOCX 是 A4 单栏、三线表和 Word 数学公式。HTML 用 `report/print.css`、浏览器原生 MathML，图片内嵌；用本机 Chromium 打开后打印为 PDF，A4、100% 比例、不勾选浏览器页眉页脚。HTML 同样含人像，**只保留在已忽略的 `local/` 内，不发布**。PDF 与 Word 均需作者补齐署名和复核说明后重新导出。

## 图表与记录

`R` 为 05 的 `outputs/repro-21`，`T` 为 `outputs/test-38`，`E` 为 06 的 `outputs/experiments`。`verify.py` 复核两份逐次 CSV（304 条验证与 608 条测试）、各自交集、测试协议及文件摘要，核对论文表 5–19。它不重算图像特征；完整重评见测试记录。若调整表格编号、列或精度，同步更新核对规则。

| 报告 | 来源与复核入口 |
|---|---|
| 图 1、5、16 | `E/edits-20` 的 G1 持久笔层与 `E/learned{,-qwen}-19` 的 G2 试画。图 1 左侧框为原图 `[12,156) × [294,393)`；图 5、16 直接读取 `fields.npy`，以运行时提示顺序解码，不从成图估计 |
| 图 2、14 | `06/outputs/m345-val` 提供图 2 首列；`E/23-val/m-024-01` 提供 `look-{1,3,4,5,6}` 及 `ink/grain`、`wet/dry`、`poster/rays` 成对起稿与成图。图 14 在发顶和左上角取 200×175 的窗口；相关系数按完整前景或背景计算，不在裁图上评分 |
| 图 3–4、表 1 | `report/{architecture,fusion}.svg`，[结构教师与画笔](../06_controllable_portrait_studio/docs/19-一句不要大波浪.md)、[单稿核验](../06_controllable_portrait_studio/docs/20-从一个设计到可撤销的一笔.md)；不用人像也能查看 SVG |
| 图 6–7、表 2–5 | `05/outputs/cuhk_preview.png` 前两行，`R/{cnn,unet-gn,gan-gn,lora}/{history.csv,run.json}`、`R/scored`；`05/outputs/gan-ablation-18` 用先导 U-Net |
| 图 8–11、表 6–9 | `T/matrix`、`T/scored`；正式清单前六位含一处过滤，图 9 按共同 33 人逐人作差，诊断例按共同集主融合最低 SSIM 取，SVG 实际渲染 |
| 图 12 | `E/25-openai-scored` 的设计、`25-decision-scored` 的独立读句、`25-art` 的 OpenAI 子集。仅导出 `25-language.json` 中的开发题、设计和核验字段及 12 格图例索引，不复制对话、解释或用量；不联网 |
| 图 13、表 10 | `E/22-val`、`22-verified-val`、`24-replay-val` 与 `06/outputs/m345-edits/checks.json`。固定提示的冷暖对照与 4 人析因实验分开 |
| 图 15、表 11–13 | `E/semantic-16-{dev,other}`、`review-18`、`{structure-bge,factor-bge}-19`、`real-flow-20`；图 15 统一裁左侧 `[0,150) × [45,445)`。`design-20` 只取逐题计分 |
| 图 17、20，表 14 | `E/finish-1/cases.csv`，`06/outputs/{compose-val,m345-val}`。追加 20 笔按媒介分组，高光从已建层 V1 独立编辑；图 20 的 V3 同时恢复背景，不作纯改宽对照 |
| 图 18、23 | [罩染复核脚本](../06_controllable_portrait_studio/scripts/check_glaze.py) → `E/glaze-29/checks.json`。`widths` 对同一 V1 比较移除罩染和直接缩线；`edges` 对 `side-final-{previous,other}` 的成图在叠笔前比较收色，保留过滤格。两图均为 `m-024-01`，不计入表 14 的 409 次预览 |
| 图 19、表 15–17 | `E/brush-19`、`s1-delta-eval`、`profile-final`、`06/outputs/{e3-validation,e3-tone-final}`。图版从 `val-42` 中三份无损网格按 `stroke_io.board` 还原原格 |
| 图 21–22、表 18–19 | `E/26-band`、`23-val`、`25-wide-val`、`26-paper-val`、`26-paper-public`、`28-paper-prior.json`；仅作补充开发研究 |
| 图 C1 | `scripts/figures.py` 的 `studio_recording` 核验录屏摘要，按播放时间截取取景、试画和四幅画。原照来源见 `data/public-samples.json` 的 `eileen_collins`（交付副本）。 |

## 提交前清单

1. **作者复核**：补姓名、学号、时间及本人研究过程；核查引用、实际分工和 AI 辅助范围，亲自改写与确认结论。原规格见仓库 `references/《深度学习应用》课程综合考核题目与要求.docx`。
2. **独立测试已完成**：保留原始 `T` 和开测前协议；六路、七路交集均为 33 人，四种子交集 17 人。后续复核以只读计分和图例为主，不让测试结果反向参与方法选择。
3. **完整应用**：在解包副本的 `code/06` 按说明启动，检查选图、相机权限、定格成画、试画、撤销与重开。区分实时预览、定格后的模型生成和录屏回放。
4. **分发与排版**：按[课程提交范围核验](guides/课程提交范围核验.md)确认图例、回放、权重及网盘可见范围。未授权不外发。终稿正文至少 5,000 字，不计图表、文献；检查 PDF 和可编辑 DOCX 中的中文字体、图注、公式、宽表及分页。
5. **最终打包**：从重新生成的干净副本组装，复核无用户数据、未用资产和密钥。更新清单，在另一个空目录解包，按 README 安装、推理和评分，验证演示。按要求只交 `学号_姓名_深度学习应用综合考核.zip`。当前脚本不压包、不上传。
