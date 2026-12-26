# 08 ·「纸上」课程交付

**只打包 `local/课程提交_定稿/` 内的四项。** `课程提交/` 和 `课程提交_润色稿/` 为先前版本，请勿混用。`08` 是制作工具，不是提交目录。本项目没有上传或压缩命令。`local/` 整体忽略，不将个人信息、人像、录屏或权重放入 Git。

```text
local/课程提交_定稿/
├── 00_阅读指南.pdf
├── 01_课程论文/               带封面的 Word、PDF
├── 02_演示材料/               无声录屏、多模型图册、矢量文件与并排图、三组编辑图版
└── 03_工程与实验复现/         README.md、05/06 源码、证据、权重、许可与 verify.py
```

初次组装的实机检查见[排练记录](排练记录.md)。这是修改前的记录，不是最终 ZIP 的验收结果。

## 最后润色

1. 在 `01_课程论文` 填姓名、学号、完成日期，核对附录 B 中个人取舍与 AI 辅助分工、论文引用和原始数据。两种格式独立排版；修改 Word 不会自动改 PDF。可用定稿 Word 另存 PDF，核对公式、宽表与分页后再替换，最后每种格式只保留一份，文件名不变。
2. 看 `00_阅读指南.pdf` 和视频，确认没有通知、账号或私密内容。录屏只截应用窗口，移除音轨，保留原时间轴及 01:07 左右旧版误判；指南已说明版本差异。若修改论文中的数字或图版，也要更新对应图册及 `03_工程与实验复现/report/报告.md` 的核验摘录；不要只改一处。
3. **许可仍须人工核实。** 详见 [07 的核验记录](../07_final_submission/guides/课程提交范围核验.md)。收件人为老师本人，不代表取得第三方授权。仅在确认有权转交图版与模型后提交。17 份自训权重包含 CUHK 相关 9 份、FS2K 相关 3 份；若依据不清，先联系数据方或学校确认，并同老师约定验收方式。不能直接删除部分权重、修改冻结清单或声称已获授权。六份 LoRA 已附底座许可全文、用途约束和改动说明。
4. 关闭 Word 和 PDF 编辑器。备份、排练环境和旧稿保存在交付目录**外**。在本项目目录运行下列检查；核查提示后自行压缩，名称为 `学号_姓名_深度学习应用综合考核.zip`。压缩后在新的短路径解包，在 `03_工程与实验复现` 再跑 `uv run --no-project --python 3.12 python verify.py`。

```powershell
uv sync --locked
uv run --locked python audit.py 课程提交_定稿
```

`audit.py` 不改文件。它检查根目录和演示文件、Word 图表和公式结构、两种论文的关键文字、PDF 图册、视频流、SVG 路径、二值图、工程清单增删与摘要、权重、许可、常见凭据特征、内嵌图片和本地说明链接，并运行 `verify.py`。封面占位符会提示，**检查通过不是提交许可**，也不能替代逐页校对、个人信息审核或运行推理。工程清单不覆盖供作者润色的论文和演示。不要在这里装 `05` / `06` 环境，先复制到其他空目录排练。

## 另起一份

制作环境：Windows x64，Python 3.12、uv、Pandoc 3.14、Edge、系统宋体和微软雅黑。依赖原研究电脑上的授权资产：

- [07](../07_final_submission/README.md) 的论文源和当前引用的 24 幅图；`07/local/paper-v6/SHA256SUMS` 用来核对审阅过的图版。封面来自 `07/local/论文-第六版-含封面审阅稿.{docx,pdf}` 的第一节和第一页。原样张是 `references/复旦大学研究生课程论文（样张）.docx`。正文重新导出，附录 A 调整为新路径，附录 B/C 取最新源文。
- `05` 和 `06` 的源码、登记权重与实验记录；用 07 的白名单导出，保持相对路径。`report/报告.md` 只含核验需要的表 5–19 和两段统计，不重复附上包含人像的整组 PNG、旧 HTML 回放、答辩稿、原始库或外部底座。
- `04/data/public/eileen_collins.jpg`、`06/checkpoints/yunet/` 和 06 的 media、api 环境。`vector_example.py` 使用本次导出工程的源码和主实验 cGAN 在 CPU 上实际生成独立示例。论文图 11 仍为原测试对照，不用于补抽或选模型。
- `references/演示视频.mp4`。首次编码后在 `local/画室.mp4` 缓存裁切结果。`local/CreativeML-Open-RAIL-M.txt` 是[模型许可原文](https://huggingface.co/spaces/CompVis/stable-diffusion-license/raw/14d42d09bffd871b1666a084fc954a50cff72ac0/license.txt)；首次获取需显式加 `--download-license`，只下载许可文本并校验固定摘要。

```powershell
uv run python -m ty check
uv run --locked python -m unittest discover -v
uv run --locked python build.py 另存审阅稿 --local-review --download-license
uv run --locked python audit.py 另存审阅稿
```

`--local-review` 表示仅在本机准备含人像和权重的副本。脚本先在 `local/` 临时目录中生成和检查，全部成功才改名，拒绝覆盖现有目录。新建副本不会继承手改 Word 内容。若仅润色文字，无须重建。
