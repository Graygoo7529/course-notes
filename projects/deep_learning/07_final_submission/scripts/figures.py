"""只读训练预览和既有验证结果。所有像素图版仅供本机课程用途。"""

import csv
from functools import cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean

from PIL import Image, ImageChops, ImageDraw, ImageFont
import resvg_py

INK = "#1c3444"
COLORS = ("#08766e", "#bb501e", "#565ab3")


@cache
def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("msyh.ttc", size)


def read(path: Path, expected: str | None = None) -> Image.Image:
    with Image.open(path) as im:
        if expected is not None and sha256(im.tobytes()).hexdigest() != expected:
            raise ValueError(f"像素与实验记录不符：{path}")
        return im.convert("RGB")


def grid(target: Path, labels: list[str], rows: list[list[Image.Image]]) -> None:
    w, h = rows[0][0].size
    gap = 10
    size = min(34, w // 8)
    header = size * 2 + gap
    canvas = Image.new("RGB", (len(labels) * (w + gap) + gap, header + len(rows) * (h + gap)), "#edf2f4")
    d = ImageDraw.Draw(canvas)
    for i, label in enumerate(labels):
        x = gap + i * (w + gap)
        d.text((x + w // 2, header // 2), label, font=font(size), anchor="mm", fill=INK)
    for j, row in enumerate(rows):
        if len(row) != len(labels) or any(im.size != (w, h) for im in row):
            raise ValueError(f"{target.name} 的图像数量或尺寸不一致")
        for i, im in enumerate(row):
            canvas.paste(im, (gap + i * (w + gap), header + j * (h + gap)))
    # 长图在 Word 中保留图注空间；不降低像素分辨率。
    dpi = max(96, round(canvas.height / 7))
    canvas.save(target, dpi=(dpi, dpi))


def architecture(target: Path) -> None:
    board = Image.new("RGB", (1660, 786), "white")
    d = ImageDraw.Draw(board)
    lanes = [
        ("训练 A", "照片与画师稿", "Res-FCN", "像素监督", "7.83 M"),
        ("训练 B", "照片与画师稿", "门控 U-Net", "续训 + PatchGAN", "26.21 M + 2.77 M"),
        ("训练 C", "画师稿与提示词", "SD 1.5 冻结", "注意力投影 LoRA", "3.19 M"),
        ("融合推理", "RGB 照片", "cGAN 初稿", "LoRA 精修", "灰稿 / 二值 / SVG"),
    ]
    for i, (label, *steps) in enumerate(lanes):
        y = 140 + 176 * i
        color = COLORS[1] if i == 3 else COLORS[0]
        d.text((82, y), label, font=font(33), anchor="mm", fill=color)
        for j, step in enumerate(steps):
            x = 350 + j * 370
            d.rounded_rectangle((x-163, y-59, x+163, y+59), 12, fill="#fff2e9" if i == 3 else "#edf5f5")
            d.text((x, y), step, font=font(32), anchor="mm", fill=INK)
            if j < 2 or (j == 2 and i == 3):
                d.text((x+185, y), "→", font=font(39), anchor="mm", fill=color)
    d.text((1460, 34), "训练参数量", font=font(28), anchor="mm", fill=INK)
    d.line((10, 580, 1650, 580), fill="#a5b9bc", width=3)
    board.save(target)


def curves(root: Path, target: Path) -> None:
    history = {}
    for key, n in (("cnn", 40), ("unet-gn", 40), ("gan-gn", 24), ("lora", 500)):
        with (root / key / "history.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != n:
            raise ValueError(f"{key} 训练日志记录不完整")
        history[key] = {k: [float(r[k]) for r in rows] for k in rows[0]}

    image = Image.new("RGB", (1740, 1010), "white")
    d = ImageDraw.Draw(image)

    def panel(i: int, title: str, low: float, high: float, lines: dict[str, list[float]], step: int = 1) -> None:
        x, y = 111 + i % 2 * 870, 115 + i // 2 * 505
        w, h = 705, 316
        d.text((x, y-98), title, font=font(32), fill=INK)
        end = max(map(len, lines.values()))
        for k in range(5):
            top = y + h * k / 4
            d.line((x, top, x+w, top), fill="#ccd7dd", width=2)
            d.text((x-12, top), f"{high-(high-low)*k/4:.3f}", font=font(25), fill=INK, anchor="rm")
        for tick in [1, *[round(end * n / 4) for n in range(1, 5)]]:
            d.text((x+w*(tick-1)/(end-1), y+h+25), str(tick*step), font=font(25), anchor="mm", fill=INK)
        for j, (name, values) in enumerate(lines.items()):
            d.text((x+215*j, y-50), name, font=font(27), fill=COLORS[j])
            if not all(low <= v <= high for v in values):
                raise ValueError(f"{name} 超出图轴范围")
            d.line([(x+w*k/(end-1), y+h*(high-v)/(high-low)) for k, v in enumerate(values)],
                   width=5, fill=COLORS[j], joint="curve")

    gan = history["gan-gn"]
    noise = history["lora"]["noise_mse"]
    panel(0, "验证 SSIM  /  轮", .69, .75, {"CNN": history["cnn"]["val_ssim"],
                                             "U-Net": history["unet-gn"]["val_ssim"], "cGAN": gan["val_ssim"]})
    panel(1, "cGAN 生成器总损失  /  续训轮", 7, 10, {"G 总损失": gan["g"]})
    panel(2, "局部对抗  /  续训轮", .12, .32, {"判别器 D": gan["d"], "G 对抗项": gan["adv"]})
    panel(3, "LoRA 噪声 MSE  /  更新步", 0, .32,
          {"每 20 步均值": [mean(noise[i:i+20]) for i in range(0, len(noise), 20)]}, 20)
    image.save(target)


def comparisons(root: Path, figures: Path, demo: Path, ids: list[str]) -> None:
    scores = json.loads((root / "scored/summary.json").read_bytes())
    source = root / "validation"
    if (scores["split"] != "val" or scores["seed"] != 42 or
            scores["source_sha256"] != sha256((source / "summary.json").read_bytes()).hexdigest()):
        raise ValueError("需要配套的主种子 42 验证结果")
    with (root / "scored/cases.csv").open() as stream:
        records = list(csv.DictReader(stream))
    if len(records) != 304 or {r["id"] for r in records} != set(ids):
        raise ValueError("不是报告所用的验证矩阵")
    hashes = {(r["id"], r["route"]): r["sha256"] for r in records if r["seed"] in ("", "42")}
    examples, vectors = [], []
    for person in ids[:5]:
        folder = source / person
        row = [read(folder / f"{key}.png") for key in ("photo", "artist")]
        for route in ("cnn", "unet", "gan", "sd", "lora", "fusion", "fusion_equal"):
            row.append(read(folder / f"{route}.png", hashes[person, route]))
        examples.append(row)
        svg = (folder / "gan.svg").read_text("utf-8")
        png = resvg_py.svg_to_bytes(svg_string=svg, skip_system_fonts=True)
        vectors.append([row[0], row[4], read(folder / "gan_binary.png"), Image.open(BytesIO(png)).convert("RGB")])
        saved = demo / person
        saved.mkdir()
        for file in ("photo.png", "gan.png", "gan_binary.png", "gan.svg"):
            copyfile(folder / file, saved / file)
    grid(figures / "04-routes.png", ["输入", "画师", "CNN", "U-Net", "cGAN", "SD", "LoRA", "融合 .35", "融合 .60"], examples)
    grid(figures / "09-vector.png", ["原照片", "cGAN", "二值线稿", "SVG 渲染"], vectors)
    copyfile(root / "val-report.html", demo / "validation.html")


def studio(exps: Path, figures: Path, demo: Path) -> None:
    eyes = exps / "26-band"
    stats = {(r["subject"], r["seed"]): r["results"] for r in json.loads((eyes / "report.json").read_bytes())["rows"]}
    strips = []
    for person, seed in [("f1-014-01", 42), ("f1-014-01", 2026), ("m-046-01", 42), ("f-011-01", 42)]:
        images = [read(eyes / person / "initial.png")]
        for stage in ("normal", "gentle", "narrow", "fused"):
            images.append(read(eyes / person / f"{seed}-{stage}.png", stats[person, seed][stage]["sha256"]))
        strips.append([image.crop((32, 155, 352, 327)) for image in images])
    grid(figures / "05-eyes.png", ["起稿", "普通 .60", "轻稿 .45", "窄窗", "宽带补细节"], strips)
    paper = exps / "26-paper-val/m-061-01"
    images = [read(exps / "23-val/m-061-01/poster/initial.png")]
    images.extend(read(paper / f"{key}.png") for key in ("base", "review", "v1", "v2"))
    grid(figures / "06-paper.png", ["网点起稿", "成图 V0", "范围核对", "原范围试画", "含候选试画"], [images])
    before, after = [read(exps / f"edits-20/m-061-01-0-v{v}.png") for v in (1, 2)]
    diff = ImageChops.difference(before, after).point(lambda p: min(255, 4*p))
    grid(figures / "07-strokes.png", ["入库原宽", "线宽 × 0.65", "绝对差 × 4"], [[before, after, diff]])
    copyfile(exps / "24-gallery/report.png", figures / "08-design.png")
    copyfile(exps / "26-rehearsal.html", demo / "refinement.html")


def render(out: Path, base: Path, exps: Path, ids: list[str]) -> None:
    figures = out / "report/figures"
    figures.mkdir()
    preview = read(base / "cuhk_preview.png")
    grid(figures / "01-data.png", ["原照片", "配对输入", "画师原图", "监督目标"], [
        [preview.crop((x, y, x+256, y+256)) for x in range(0, 1024, 256)] for y in (22, 300)
    ])
    architecture(figures / "02-models.png")
    curves(base / "repro-21", figures / "03-training.png")
    comparisons(base / "repro-21", figures, out / "demo", ids)
    studio(exps, figures, out / "demo")
