# 07 · 深度学习应用期末交付

本项目专门维护**报告原稿、制图、答辩与交付副本**。算法仍在 [05](../05_final_face_sketch_synthesis/README.md) 和 [06](../06_controllable_portrait_studio/README.md) 开发。这里不维护第二份模型实现，不接管前端。当前为验证版，不是可直接提交的最终包。

| 想做什么 | 入口 |
|---|---|
| 读论文 | [报告 Markdown](report/报告.md) · [图表与记录](#图表与记录) · [研究路线](../06_controllable_portrait_studio/docs/28-从实验到期末报告.md) |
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

# 不需权重与实验输出：只生成算法、锁文件、依赖、数据清单与说明
uv run --locked python -m scripts.prepare code-only
uv run --locked python local/code-only/verify.py

# 有本地实验资产且有权处理相应人像时：另起一个完整的验证排练副本
uv run --locked python -m scripts.prepare rehearsal --weights --portraits
uv run --locked python local/rehearsal/verify.py
```

名称必须是未使用的新目录名。已有 `rehearsal` 就换 `rehearsal-02`。脚本仅在 `local/` 下创建副本，制图时同步刷新 `report/figures/` 供源 Markdown 预览。两个位置都已忽略；克隆仓库不会得到人像、权重或生成结果。正式提交前不要用 `git add -f` 绕开规则。两个可选开关彼此独立：

- `--weights` 根据 `weights.sha256` 逐个复制并复核登记文件和加载所需的训练记录。只含自训资产，底座、解析器、感知模型等按说明从发布方获得。无自动下载。
- `--portraits` 需要已有训练预览、`05/outputs/{repro-21,gan-ablation-18}`、`06/outputs/{compose-val,e3-tone-final,experiments}` 的相应记录和已导出的离线页。只取下列指定图组和统计，包含可识别的验证人像及派生图，不读取独立测试图。若源记录不全，先用代码版，不能用随意样图补位。

导出以 Git 已登记的源文件列表和当前工作区内容为准。只取 `src/`、`scripts/`、`tests/` 中代码和指定实验资源，以及锁文件、项目配置和划分；不复制 `.env`、前端、整棵 `outputs/`、真实用户工程或原始数据。`06` 单独排除依赖 `web/` 的 `tests/test_api.py`，完整应用交接时再还原。两个 `requirements.txt` 分别从锁文件导出；该格式会将 CUDA 源作为全局额外索引，建议以 `uv sync --locked` 加相应 extras 安装。`SHA256SUMS` 记录本次导出的文件字节，不能代替冻结源码提交和分发审核。

```text
local/<名称>/
├─ README.md、verify.py、SHA256SUMS
├─ code/05/、code/06/          各含 README、源码、脚本、测试、requirements.txt 和 uv.lock
├─ data/README.md             唯一划分在 code/05/data/splits/
├─ WEIGHTS.md、weights.sha256
├─ weights/05/、weights/06/    --weights
├─ report/报告.md、figures/    --portraits
├─ evidence/                  训练、逐人和机制实验记录
└─ demo/                      答辩稿、两个 HTML 回放、五组原始对比文件
```

报告演练可从 `report/` 下用已安装的 Pandoc 转换，另存到 `local/`，不要把预览当成正式排版：

```powershell
cd report
pandoc 报告.md -f markdown-implicit_figures -t docx -o ../local/报告预览.docx
```

## 图表与记录

`R` 为 05 的 `outputs/repro-21`，`E` 为 06 的 `outputs/experiments`。图 1–9 在 `report/figures/`，图 9 使用 resvg 渲染实际 SVG。数字用验证记录，不从预览图片反推。`verify.py` 从 304 行 CSV 复核七路交集的逐人平均，并对照 Markdown 表 4、8、9 和相应实验记录，不重算 FID 或图像特征。若调整这三张表的编号、列或精度，同步更新核对规则。

| 报告 | 来源与复核入口 |
|---|---|
| 图 1、表 1 | `05/outputs/cuhk_preview.png` 前两行；`cuhk_audit.json`、JSON/CSV 划分 |
| 图 2–3、表 2 | `R/{cnn,unet-gn,gan-gn,lora}/{history.csv,run.json}`、`R/validation/summary.json`；图 2 为数据流说明，图 3 四个子图来自实测 |
| 表 3 | `05/outputs/gan-ablation-18/{supervised,adv,adv_fm}.json`；先导 U-Net 初始化，非重训权重 |
| 图 4、9，表 4–7 | `R/validation`、`R/scored`；顺序取验证清单前五人，离线页 `R/val-report.html` |
| 图 5、表 8 | `E/26-band/report.json` 和各人画布 `x=[32,352), y=[155,327)`，包括事后选出的失败和退步例 |
| 图 6、表 9 | `E/23-val`、`25-wide-val`、`26-paper-val`、`26-paper-public`、`28-paper-prior.json`；对位、错位与放射底反例 |
| 图 7、笔层 | `E/edits-20/run.json` 与 `m-061-01-0-v{1,2}.png`；底层对照在 `06/outputs/e3-tone-final/metrics.json`，普通编辑见 `compose-val/report.json` |
| 图 8、设计 | `E/24-gallery/report.png`、`24-replay-val/report.json`；从 `25-{openai,gemini}-scored` 仅摘取 18 道开发题的规范化设计与配色核验字段 |

## 提交前清单

1. **作者复核**：补姓名、学号、时间及本人研究过程；核查引用、实际分工和 AI 辅助范围，亲自改写与确认结论。原规格见仓库 `references/《深度学习应用》课程综合考核题目与要求.docx`。
2. **独立测试**：先冻结源码提交、配置、权重、划分、主种子、附加对照、过滤与图例选取规则。建议按清单前五位展示，保留失败格，不足五组有效例则依序追加。确认后单独执行 38 人测试，生成和计分均显式选择测试划分；主矩阵 570 次，加 38 次附加对照共 608 次，均为计划数。另做正式测试图版；现有验证导出不能改名替代。补正文第 6.7 节、摘要与结论。
3. **完整应用**：由前端协作者提供固定版本、启动和构建说明、所需静态文件、设备与权限记录。单列 `app/`，保留和后端匹配的源码与静态资源，复用同一权重清单；先核对相对路径再做干净启动。真实上传与相机各一条，记录版本、冷/热耗时、确认、撤销、重开、权限拒绝及过滤。替换第 7.3 节，避免将离线回放写成真机。现在不建空壳网站。
4. **分发与排版**：逐项确认原照、画师稿、合成派生图、适配器与自训权重能否私下提交。未授权不外发。终稿正文至少 5,000 字，不计图表、文献；检查 PDF 和可编辑 DOCX 中的中文字体、图注、公式、宽表及分页。
5. **最终打包**：从重新生成的干净副本组装，复核无用户数据、未用资产和密钥。更新清单，在另一个空目录解包，按 README 安装、推理和评分，验证演示。按要求只交 `学号_姓名_深度学习应用综合考核.zip`。当前脚本不压包、不上传。
