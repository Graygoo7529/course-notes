# 09 ·「纸上」个人站点公开版制作与打包

本子工作区将《面向连续编辑的人脸素描生成：从条件结构场到可重绘笔层》整理为面向个人站点（`graygoo-site.com`）公开发布的网页自包含版本包（Bundle），严格隔离受控数据集肖像与课程个人信息。

## 版权、隐私与网页编排调整

1. **实机录屏与验证分开**：文首保留无声录屏（`paper-studio-demo.mp4`）中约 `01:07` 的眼部指令误判及随后版本变化。去色与直接缩线的对照见第 6.6 节、图 16。
2. **公开图版与实验来源**：
   - 保留表 1–19，区分配对素描主实验、开发验证与合成笔画实验。图 6、8 使用训练记录和独立测试数值，图 17 使用合成弧线；图 3、4 为矢量方法图。
   - 录屏与 15 幅定性人像图版使用 [NASA 发布的 Eileen M. Collins 肖像](https://images.nasa.gov/details/S99-00858)（Robert Markowitz / NASA，`S99-00858`），不计入独立测试。原照来源、生成内容及非认可声明见正文和 [NASA 影像使用指南](https://www.nasa.gov/nasa-brand-center/images-and-media/)。
   - 图 20 复用 `06` 的侧发建层与内缘对照，两个版本共用侧发选区，均排除中央保留带。制图时核验区外和过渡带远端像素，以无损 WebP 输出；`local/figures_manifest.json` 中的 `edge_check` 仅对应这幅演示图，不替代 59 张验证稿的统计。
3. **隐私与研究说明**：去除姓名、学号、选课代码、课程提交包内部路径及内部模型代号，保留简短的课程来源和 AI 辅助说明。
4. **站点同包配额合规**：所有位图均输出为高画质 WebP（单图远低于 `2 MiB` 上限），同包 MP4 视频低于 `20 MiB` 上限，整包总大小控制在 `17~19 MiB`（低于站点 `32 MiB` 上限）。

## 本地构建与审计命令

```powershell
# 1. 初始化本工作区环境与类型检查
uv sync --locked
uv run python -m ty check

# 2. 调用 06 的 GPU media 环境在 NASA 公开肖像上生成全部图版（输出至已忽略的 local/bundle/assets/）
uv run --directory ..\06_controllable_portrait_studio --locked --extra media python ..\09_public_site_release\render_public_figures.py

# 3. 组装 manifest.toml / index.md 并执行隐私、版权、引用闭环与体积审计
uv run --locked python build_and_audit.py
```
