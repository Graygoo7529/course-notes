"""从已经审阅的论文图格和原始统计生成指南、对照图册与演示页。"""

from base64 import b64encode
from collections.abc import Sequence
from html import escape
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page
import resvg_py

from layout import DEMO, EDITS, ENGINE, GUIDE, MODELS, ROOT, VECTOR


def image(im: Image.Image) -> str:
    buf = BytesIO()
    im.save(buf, "PNG")
    return '<img src="data:image/png;base64,' + b64encode(buf.getvalue()).decode() + '">'


def sheet(label: str, number: str, content: str, source: str, *, guide: bool = False) -> str:
    # 与 06 画室同一枚印章。
    seal = """<svg viewBox="0 0 36 36"><rect width="36" height="36" rx="10" fill="currentColor"/>
      <path d="M9 17C13 11 27 5 24 12S8 28 11 28C14 28 25 15 27 18S18 27 20 28L27 25"
       fill="none" stroke="#fff" stroke-width="2.3" stroke-linecap="round"/></svg>"""
    return f"""<section class="{'guide' if guide else 'folio'}">
    <header><div class="brand">{seal}纸上</div><span>{label}</span><b>{number}</b></header>
    {content}
    <footer><span>{source}</span><span>深度学习应用　 /　仅供课程评阅</span></footer></section>"""


def print_pages(page: Page, path: Path, html: str) -> None:
    style = (ROOT / "print.css").read_text("utf-8")
    if path.name == GUIDE:
        style += "@page { size: A4 portrait; }"
    page.set_content(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                     f'<title>{path.stem}</title><style>{style}</style><body>{html}</body></html>')
    page.evaluate("document.fonts.ready")
    bad = page.evaluate("""() => Array.from(document.querySelectorAll("section")).filter(s =>
      s.scrollWidth > s.clientWidth + 1 || s.scrollHeight > s.clientHeight + 1 ||
      s.querySelector("footer").getBoundingClientRect().bottom > s.getBoundingClientRect().bottom - 20 ||
      Array.from(s.querySelectorAll("img")).some(i => !i.naturalWidth)).length""")
    if bad:
        raise ValueError(f"{path.name} 有 {bad} 页溢出或缺图")
    if path.suffix == ".png":
        page.locator("section").screenshot(path=path)
    else:
        page.pdf(path=path, print_background=True, prefer_css_page_size=True)


def strip(items: Sequence[tuple[str, Image.Image]]) -> str:
    return '<div class="gallery">' + "".join(
        f"<figure>{image(im)}<figcaption>{name}</figcaption></figure>" for name, im in items
    ) + "</div>"


def guide(figures: Path, vector: Path) -> str:
    # C1 下排：去掉时间条与悬浮按钮，四格等比裁到相同窗口；全图仍见论文。
    board = Image.open(figures / "C1-studio.png")
    if board.size != (2416, 1700):
        raise ValueError("图 C1 版式变化，请核对裁切窗口")
    items = [("配准照片", Image.open(vector / "01_配准源图.png").crop((32, 60, 352, 460)))]
    for i, name in enumerate(("复古彩漫", "冷调素描", "局部罩染", "水彩成稿")):
        x = 608 * i + 40
        items.append((name, board.crop((x, 1034, x+512, 1674))))
    return sheet("复旦大学　 /　研究生课程论文　 ·　阅读指南", "EIE60022.01", f"""
    <h1>面向连续编辑的人脸素描生成</h1>
    <p class="subtitle">从条件结构场到可重绘笔层</p>
    {strip(items)}
    <p class="lead"><strong>给头发染上水彩，再把铅笔线画细。现在只去掉颜色，线会变回去吗？</strong><br>
    「纸上」分开保存笔画路径、线宽和材质。图 18 对比了两条编辑路径：在 19 位验证人物的 38 幅素描上，移除罩染后的结果与直接缩线逐像素相同。</p>
    <article><b>01</b><div><h2>课程论文　 /　PDF 与可编辑 Word</h2>
    <p>第 3 节介绍生成与笔层，第 5 节比较独立测试结果。第 6.6 节回答上面的问题，第 7 节讨论只剩一张位图时的局限。</p></div></article>
    <article><b>02</b><div><h2>演示材料　 /　先看 2 分 27 秒的画室录屏</h2>
    <p>00:09 彩漫成画　 ·　00:58 冷调素描　 ·　01:42 滑动试画　 ·　02:27 水彩<br>
    同目录可看多模型对比、放大真实 SVG，或查看三组连续编辑与跨媒介图版。</p></div></article>
    <article><b>03</b><div><h2>工程与实验复现　 /　从 README.md 开始</h2>
    <p>在工程目录运行 python verify.py 核对文件和统计，无需 GPU。code/05 包含训练、推理和计分脚本，code/06 包含画室网页与绘画算法。</p></div></article>
    <aside>录屏保留了开发过程。约 01:07，旧版把眼部提亮误解为发束高光。交付版会提示不支持单独调整眼睛亮度，不会改动头发。录屏与独立矢量示例均不计入测试。</aside>
    """, "原照：Robert Markowitz / NASA，S99-00858　 ·　画作由「纸上」生成", guide=True)


def comparison(project: Path, figures: Path) -> str:
    score = json.loads((project / "evidence/test-38/scored/summary.json").read_bytes())
    split = json.loads((project / "code/05/data/splits/cuhk_subject_splits.json").read_bytes())
    names = [r["subject_id"] for r in split["test"][:6]]
    group = score["with_control"]
    routes = {"cnn": "CNN", "unet": "门控 U-Net", "gan": "cGAN", "sd": "原生 SD",
              "lora": "SD + LoRA", "fusion": "融合 0.35", "fusion_equal": "融合 0.60"}
    board = Image.open(figures / "08-test.png")
    if board.size != (1916, 1633) or [n for n in names if n not in group["common_ids"]] != [names[1]]:
        raise ValueError("图 8 的行列布局或共同集变化")
    labels = "".join(f"<span>{name}</span>" for name in ("输入", "画师稿", *routes.values()))
    pages = []
    for index, start in enumerate((0, 3), 1):
        matrix = labels
        for i in range(start, start + 3):
            y = 49 + 264 * i
            for col in range(9):
                x = 8 + col * 212
                matrix += image(board.crop((x, y, x+204, y+256)))
        rows = "　 /　".join(names[start:start+3])
        hint = ("第 2 行原生 SD 触发过滤，保留缺格。其余路线仍展示同一人物的实际结果。"
                if start == 0 else "按原顺序展示到第 6 人，得到五组完整对照。融合两列共用 cGAN 初稿，只改变重绘强度。")
        pages.append(sheet("独立测试　 /　多模型生成效果对比", f"0{index} — 03", f"""
        <h1>同一张照片，七种生成条件</h1>
        <p>自上而下：{escape(rows)}。灰稿均取 204 × 256 有效区，扩散种子 42。</p>
        <div class="matrix">{matrix}</div><p>{hint}</p>""",
        "CUFS · CUHK Student　 /　论文图 8　 /　前六位测试人物，未经补抽"))
    rows = ""
    for key, title in routes.items():
        metrics = group["common"][key]
        rows += (f"<tr><td>{title}</td><td>{group['available'][key]['n']} / {score['n']}</td>"
                 f"<td>{metrics['psnr']:.2f}</td><td>{metrics['ssim']:.4f}</td>"
                 f"<td>{metrics['lpips']:.4f}</td><td>{metrics['fid']:.2f}</td></tr>")
    effect = score["effects"]["fusion_equal-lora"]
    pages.append(sheet("独立测试　 /　多模型生成效果对比", "03 — 03", f"""
    <h1>换一张初稿，结构和感知距离怎样变化？</h1>
    <p>每路有效人数分别统计。右侧四项指标只比较七路均有效的 {len(group['common_ids'])} 人，箭头表示更优方向。</p>
    <table><tr><th>生成条件</th><th>有效人数</th><th>PSNR ↑</th><th>SSIM ↑</th>
    <th>LPIPS ↓</th><th>FID ↓</th></tr>{rows}</table>
    <p class="remark"><strong>等强度对照。</strong> 对比 SD + LoRA 与融合 0.60：两者的重绘强度相同。
    将照片换成 cGAN 初稿后，{effect['ssim']['wins']} 人的 SSIM 上升，均值增加 {effect['ssim']['mean']:.4f}，
    但只有 {effect['lpips']['wins']} 人的 LPIPS 下降。更接近参考稿的结构，并不保证每张画的感知距离都更小。</p>
    <p>融合 0.35 为验证阶段选定的主方案。0.60 是附加对照。小样本 FID 只作同批比较。</p>
    """, "CUFS · CUHK Student　 /　论文表 6、7　 /　evidence/test-38/scored/"))
    return "".join(pages)


STUDIES = [
    ("01_同源跨媒介", "同一份结构，五种起稿", "02-media.png", "图 2",
     "首列是同一人的照片和 cGAN 结构稿。沿每列从上往下看：上方是送入扩散模型的起稿，下方是成图。",
     "水彩的飞白、漫画的网点和放射纹，在起稿时已经出现。五列是不同配方，并非同一幅画的五个版本。"),
    ("02_保留路径改线宽", "换发型，还是只画细一点？", "01-teaser.png", "图 1",
     "蓝框标出同一观察位置。先比较三种发型的侧发轮廓，再对照最后两列的发梢。",
     "只有 (d) 到 (e) 沿用同一笔层。274 笔的路径保持不变，宽度乘 0.65；前三种造型由结构网络和画笔独立绘制。"),
    ("03_罩染与去色", "去掉水彩，保留改细的铅笔线", "18-glaze.png", "图 18",
     "同一幅素描依次经历发区罩染、缩线和去色。橙框下方是对应局部；末列将缩线前后的绝对差放大七倍。",
     "对照从第一列直接缩线。19 人、每人两幅素描，均保留 160 笔。38 幅去色结果与各自的直接缩线对照逐像素一致。"),
]


def render(page: Page, base: Path, figures: Path) -> None:
    demo = base / DEMO
    vector = demo / VECTOR
    print_pages(page, base / GUIDE, guide(figures, vector))
    print_pages(page, demo / MODELS, comparison(base / ENGINE, figures))
    svg = (vector / "04_矢量线稿.svg").read_text("utf-8")
    preview = resvg_py.svg_to_bytes(svg_string=svg, width=612, skip_system_fonts=True)
    frames = [(name, Image.open(vector / file)) for name, file in [
        ("配准源图", "01_配准源图.png"), ("cGAN 素描", "02_生成素描.png"), ("二值线稿", "03_二值线稿.png")]]
    frames.append(("SVG 路径渲染", Image.open(BytesIO(preview))))
    print_pages(page, vector / "05_并排对比.png", sheet("补充演示　 /　素描与矢量化", "01 — 01", f"""
    <h1>从一张照片到可缩放的轮廓</h1>
    <p>先用 YuNet 定位并配准，再用主实验 cGAN 生成灰稿。二值化后，沿墨迹外缘拟合闭合路径。</p>
    {strip(frames)}
    <p class="remark">第四格直接渲染自同目录的 <strong>04_矢量线稿.svg</strong>。打开原文件可自由放大。
    这些路径描述墨迹的轮廓，不记录每一笔的中心线、宽度和落笔顺序。</p>
    <p>此例与录屏采用同一公开人像，不属于 CUHK 数据集，不计入论文独立测试。</p>""",
    "原照：Robert Markowitz / NASA，S99-00858　 ·　素描与矢量结果由本项目生成"))
    (demo / EDITS).mkdir()
    for i, (name, headline, file, ref, intro, note) in enumerate(STUDIES, 1):
        print_pages(page, demo / EDITS / f"{name}.pdf", sheet(
            "开发验证　 /　连续编辑与跨媒介展示", f"0{i} — 03",
            f'<h1>{headline}</h1><p>{intro}</p><div class="plate">{image(Image.open(figures/file))}</div>'
            f'<p class="remark">{note}</p>', f"CUFS · CUHK Student　 /　验证人物 m-024-01　 /　论文{ref}"))
