# 09 ·「纸上」个人站点公开版制作与打包

本子工作区将《面向连续编辑的人脸素描生成：从条件结构场到可重绘笔层》整理为面向个人站点（`graygoo-site.com`）公开发布的网页自包含版本包（Bundle），严格隔离受控数据集肖像与课程个人信息。

## 版权、隐私与网页编排调整

1. **顶栏实机视频与交互导览**：将已剥离音轨与元数据的纯网页录屏（`paper-studio-demo.mp4`，13.57 MiB，全程仅使用 NASA 公有领域肖像 `S99-00858`）置于文首首段，配合「纸上」两阶段创作与核心解耦问题导览，随后衔接完整研究正文与定量实验。
2. **全套定性图版替换为 NASA 公有领域肖像**：
   - 保留 CUFS / CUHK Student 与 FS2K 基准上的全部定量表格（表 1–19）、训练曲线（图 6）、33 人配对差散点（图 8）及程序合成弧线灰底分解（图 17），完全不读取任何受试学生图像或画师原稿文件；
   - 其余 15 幅定性人像展示图全部基于 NASA 公有领域肖像（Commander Eileen M. Collins，Robert Markowitz / NASA，`S99-00858`）与同一套冻结模型权重重新渲染，方法框图（图 3、图 4）直接采用原生矢量 SVG；
   - 省略仅针对 CUHK 扫描黑边或特定受试者个案的 3 幅原始图版，将其诊断结论保留在文字与表 18 中，全篇图号重排为连续的 **图 1–20**。
3. **隐私与内部表述清理**：清除姓名、学号、选课代码、课程提交包内部路径及课程评分用 AI 辅助分工声明；将本机网关模型封装代号统一改为通用的学术功能表述。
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
