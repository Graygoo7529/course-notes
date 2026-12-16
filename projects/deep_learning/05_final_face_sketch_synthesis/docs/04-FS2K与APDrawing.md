# FS2K 与 APDrawing：同一份初稿能否切换画法？

**这次做了什么？** 取得两份作者发布的原始 ZIP，核对配对与划分，按画稿来源训练四份独立的 SD 1.5 LoRA。然后把它们与已有的 CUHK LoRA 加载到同一个底座，固定初稿、文本、种子和强度，只改变当前启用的适配器。没有把新数据混入 CUHK 基线，也没有把四次风格微调称作风格条件 GAN。

## 1. 来源与版本

| 数据集 | 作者入口 | 项目内路径 | 字节数 |
|---|---|---|---:|
| FS2K | [发布页](https://github.com/DengPingFan/FS2K) · [Google Drive](https://drive.google.com/file/d/1saIMhQ3dc5_ftkfGmBPbCluRn_zy7QQp/view?usp=sharing) | `data/raw/FS2K.zip` | 109,690,732 |
| APDrawing | [发布页](https://github.com/yiranran/APDrawingGAN) · [清华大学下载](https://cg.cs.tsinghua.edu.cn/people/~Yongjin/APDrawingDB.zip) | `data/raw/APDrawingDB.zip` | 211,490,216 |

两份存档均通过 ZIP CRC 检查。本机计算的 SHA-256（用于锁定本次获取的文件，不是作者签名）：

```text
90cf0bb8fa658ed0e0b21bf82c0a51a67d63973a406d4b511cc87be251748098  FS2K.zip
41eaf3772b4114f06a7ec209082df3dd900401bb83e510538f02eb38e4b4c27b  APDrawingDB.zip
```

读取了存档内的 `FS2K/README.pdf` 和 `APDrawingDB/readme.md`。两者均说明了研究用途或引用方法，未找到对照片、画稿及派生权重进行任意再分发的明确许可。代码仓库许可证不自动覆盖这些内容。本次仅做本地课程研究，图像、压缩包与权重均不入 Git。若公开部署或随作业分发权重，应先核实使用范围；对外演示优先用本人或经授权的输入。

引用：

- D.-P. Fan et al. [Facial-Sketch Synthesis: A New Challenge](https://doi.org/10.1007/s11633-022-1349-9). *Machine Intelligence Research*, 2022.
- R. Yi et al. [APDrawingGAN: Generating Artistic Portrait Drawings from Face Photos with Hierarchical GANs](https://openaccess.thecvf.com/content_CVPR_2019/html/Yi_APDrawingGAN_Generating_Artistic_Portrait_Drawings_From_Face_Photos_With_Hierarchical_CVPR_2019_paper.html). *CVPR*, 2019.

## 2. 先看画师稿，再决定怎样训练

![图 4：仅从训练部分按清单等间隔取样。由上到下为 FS2K 原始标签 0、1、2 和 APDrawing 原稿](../outputs/report/train-samples.jpg)

| 来源 | 训练原稿 | 官方测试 | 训练稿亮像素 ≥235 | 暗像素 <80 |
|---|---:|---:|---:|---:|
| `fs2k-0` | 357 | 619 | 75.16% | 3.23% |
| `fs2k-1` | 350 | 381 | 57.95% | 13.55% |
| `fs2k-2` | 351 | 46 | 21.47% | 6.03% |
| `apdrawing` | 70 | 70 | 79.38% | 18.31% |

每张原稿独立转灰度、计算比例，再按图平均，不用补白后的图做统计。APDrawing 的亮、暗区加起来占约 97.7%，中间灰度很少，黑白关系比一般铅笔稿强。`fs2k-2` 的留白率低不一定代表排线更密；纸张底色、扫描方式与取景也会影响它。

**FS2K：目录名不是风格。** 实际读取 `anno_train.json`、`anno_test.json`，全部 2,104 对尺寸匹配。`style` 使用从零开始的整数，训练计数为 357、350、351；发布说明表为 357、351、350，后两项相反。这里以逐图 JSON 为准，不根据说明表重新贴标签。`photo3/image0449.JPG` 有大写扩展名，`sketch2` 下有 PNG，配对不能只拼小写 `.jpg`。

训练部分的标签 0、1 全部来自 `photo1`，而标签 2 来自 `photo2` 的 98 对和 `photo3` 的 253 对。画法与来源、分辨率、姿态等因素可能混在一起。官方说明中 `photo2` 的 98 张照片只来自 8 位演员，不能把照片数理解为独立人数。官方文件划分和无完全重复像素都不等于严格的身份互斥。若下一步训练条件 GAN，应先检查重复人物和几何配准，按人物分组留验证集，不用官方测试集来挑参数。

**APDrawing：420 个训练文件不是 420 位画师或人物。** 每张 1024×512 拼图左半为照片，右半为画稿。70 个原始训练编号各有原图和 `-r1/-r2/-r3/-s1/-s2` 共六个版本。LoRA 只用无后缀原稿；另有 70 个测试编号，两组原始编号无重叠。490 份五点坐标和掩膜都能读取。前景掩膜能分离人像与背景，不能当作眉眼、发丝等部位标注。

## 3. 训练与切换

新适配器将训练画稿转灰度、等比补白至 384×384、复制到三通道。仅使用画稿，不输入对应照片。沿用 SD 1.5、Q/K/V/输出投影、rank = alpha = 16、AdamW、学习率 $10^{-4}$、batch 2、BF16 和种子 2026。每份 400 步、3,188,736 个可训练参数，权重各 12,792,952 字节。训练耗时包括加载与编码缓存，不含下载和推理。

| 新适配器 | 训练用时 | 每张原稿的期望抽样次数 | 权重 SHA-256 前 12 位 |
|---|---:|---:|---|
| `fs2k-0` | 93.6 s | 2.24 | `dee79b8a52e6` |
| `fs2k-1` | 92.0 s | 2.29 | `04cd5e4917dc` |
| `fs2k-2` | 90.2 s | 2.28 | `9f69367983ee` |
| `apdrawing` | 79.4 s | 11.43 | `2a2cb0d9b286` |

每步从缓存中有放回地抽样两次，表中期望次数是 $800/N$，不表示每张图都被抽到了。APDrawing 更容易反复见到同一张稿，需留意记忆化。`train_keys.txt` 是可抽样的训练池，不是抽样顺序。原 CUHK 适配器为 384×480、500 步、另一条训练提示词，因此下图只能比较现有适配器的表现，不能把差异全归因于数据集。

![图 5：同一行使用相同的 cGAN 初稿，只切换扩散适配器。SD 列是关掉全部 LoRA 后的初稿重绘](../outputs/artwork/all-styles/comparison.png)

从 CUHK 验证清单取前四人。用 GroupNorm 版 cGAN 第 19 轮权重生成初稿。每个输出都重置种子 42，DPM-Solver++、名义 30 步、强度 0.65（实际 19 步）、CFG 5。只启用当前列的一个适配器，权重为 1。下面是四份新适配器训练时和图 5 所有扩散列推理时共用的提示词：

```text
a black and white hand drawn portrait, expressive strokes, clean white paper background
```

**读图建议。** 沿第一行看眉眼，沿第三行看头发和下颌。`fs2k-0` 更突出稀疏轮廓，`fs2k-1` 的眉眼与发丝对比更重，`fs2k-2` 有较多柔和明暗过渡；APDrawing 多次出现大块黑发与细轮廓。换画法也会改变眼裂、下颌和表情。第四人 `fs2k-2` 被底座过滤，保留空格，不更换种子补图。共尝试 4 人 ×（原生 SD + 5 份 LoRA）= 24 次扩散推理，有效 23 次。

**能得出的结论：** 不重新加载底座就能切换画法。先挂三份、再挂五份的两次运行中，共有的原生 SD、CUHK、`fs2k-1`、APDrawing 四列在四人上的 PNG 逐字节一致。这里只验证了本机这两种加载组合，不保证任意硬件复现逐像素相同，更没有验证身份不变。直出 cGAN 和受控重绘的分工见[整体设计](03-期末报告素材库.md)。

## 4. 复现入口

按 [README](../README.md) 准备环境、CUHK 划分、SD 底座和首轮权重，再将原始 ZIP 放到表中路径，不需解压。在项目根目录执行：

```powershell
uv run python scripts/audit_styles.py
$pilot = "outputs/pilot"
$styles = "outputs/artwork"
foreach ($key in @("fs2k-0", "fs2k-1", "fs2k-2", "apdrawing")) {
    uv run --extra diffusion python scripts/train_sd_lora.py --style $key --steps 400 --batch-size 2 --out "$styles/$key"
    if ($LASTEXITCODE -ne 0) { throw "训练失败：$key" }
}
uv run --extra diffusion python scripts/compare_styles.py --gan "$pilot/gan-gn/best.pt" --adapters "$pilot/lora" "$styles/fs2k-0" "$styles/fs2k-1" "$styles/fs2k-2" "$styles/apdrawing" --out "$styles/all-styles"
```

`--out` 禁止覆盖。复训请把 `$styles` 换成新目录；本机已有权重时只运行最后一条，并改用新的输出名。每个训练目录有 `history.csv`、`train_keys.txt`、`run.json` 和 `pytorch_lora_weights.safetensors`。`all-styles/run.json` 有各适配器完整哈希和被过滤项，`outputs/report/style-data.json` 有原始标签与照片来源交叉计数。`evaluate.py` 仍限定与 CUHK 相同划分的 LoRA；外部风格只走 `compare_styles.py`，不混入正式评测表。
