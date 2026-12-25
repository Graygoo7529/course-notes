"""用封存的测试输出和画室开发记录排图，不调用生成模型。"""

import csv
from functools import cache
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
from shutil import copyfile
from statistics import mean

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont
import resvg_py

INK = "#172334"
COLORS = ("#006798", "#b8440c", "#554084")


@cache
def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("msyh.ttc", size)


def read(path: Path, expected: str | None = None) -> Image.Image:
    with Image.open(path) as im:
        if expected is not None and sha256(im.tobytes()).hexdigest() != expected:
            raise ValueError(f"像素与实验记录不符：{path}")
        return im.convert("RGB")


def grid(target: Path, labels: list[str], rows: list[list[Image.Image]], *,
         second_labels: list[str] | None = None, row_labels: list[str] | None = None,
         subtitles: list[str] | None = None) -> None:
    w, h = rows[0][0].size
    gap = 8
    size = min(36, w // 7)
    if subtitles and (len(subtitles) != len(labels) or second_labels):
        raise ValueError("副标题须与单行列标题逐列配对")
    header = round(size * 1.7)
    headers = 2 if second_labels else 1
    margin = 0 if not row_labels else round(max(font(size).getlength(s) for s in row_labels)) + gap
    extra = size + gap if subtitles else 0
    canvas = Image.new("RGB", (margin + len(labels)*(w+gap) + gap, headers*header + extra + len(rows)*(h+gap)), "white")
    d = ImageDraw.Draw(canvas)
    y = 0
    for j, row in enumerate(rows):
        if len(row) != len(labels) or any(im.size != (w, h) for im in row):
            raise ValueError(f"{target.name} 的图像数量或尺寸不一致")
        if j < headers:
            for i, label in enumerate(labels if j == 0 else second_labels or []):
                x = margin + gap + i * (w + gap)
                if font(size).getlength(label) > w:
                    raise ValueError(f"{target.name} 列标题过长：{label}")
                d.text((x + w // 2, y + header // 2), label, font=font(size), anchor="mm", fill=INK)
            y += header
            if j == 0 and subtitles:
                subfont = font(round(.9*size))
                for i, caption in enumerate(subtitles):
                    if subfont.getlength(caption) > w:
                        raise ValueError(f"{target.name} 列副标题过长：{caption}")
                    x = margin + gap + i*(w+gap) + w//2
                    d.text((x, y+size//3), caption, font=subfont, anchor="mm", fill="#40566b")
                y += extra
        if row_labels:
            d.text((margin // 2, y + h // 2), row_labels[j], font=font(size), anchor="mm", fill=INK)
        for i, im in enumerate(row):
            canvas.paste(im, (margin + gap + i * (w + gap), y))
        y += h + gap
    # 长图在 Word 中保留图注空间；不降低像素分辨率。
    dpi = max(96, round(canvas.height / 7))
    canvas.save(target, dpi=(dpi, dpi))


def diagram(svg: Path, target: Path) -> None:
    # 保留矢量源供修改；Word 嵌入用本机中文字体渲染后的高分辨率 PNG。
    fonts = [str(ImageFont.truetype(name, 32).path) for name in ("msyh.ttc", "msyhbd.ttc")]
    target.write_bytes(resvg_py.svg_to_bytes(svg_path=str(svg), width=2600,
                                             font_files=fonts, skip_system_fonts=True))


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
    panel(0, "(a) 验证 SSIM  /  轮", .69, .75, {"CNN": history["cnn"]["val_ssim"],
                                             "U-Net": history["unet-gn"]["val_ssim"], "cGAN": gan["val_ssim"]})
    panel(1, "(b) 生成器总损失  /  续训轮", 7, 10, {"G 总损失": gan["g"]})
    panel(2, "(c) 局部对抗  /  续训轮", .12, .32, {"判别器 D": gan["d"], "G 对抗项": gan["adv"]})
    panel(3, "(d) LoRA 噪声 MSE  /  更新步", 0, .32,
          {"每 20 步均值": [mean(noise[i:i+20]) for i in range(0, len(noise), 20)]}, 20)
    image.save(target)


def selected_ids(ids: list[str], common: list[str]) -> list[str]:
    """保持原顺序与缺失格，直到有五个完整人物。"""
    if len(common) < 5:
        raise ValueError("七路完整人物不足五位")
    return ids[:ids.index(common[4]) + 1]


def paired_effects(primary: dict, common: list[str], target: Path) -> None:
    """两个面板共用坐标。每个点均为同一人的两个分数差，不按结果选人。"""
    image = Image.new("RGB", (1840, 815), "white")
    d = ImageDraw.Draw(image)
    for j, (ref, title) in enumerate((("lora", "(a) 固定强度 0.60：照片 → 结构稿"),
                                      ("fusion", "(b) 固定结构稿：0.35 → 0.60"))):
        x0, y0 = j*920+310, 335
        d.text((x0+200, 38), title, anchor="mm", font=font(36), fill=INK)
        for tick in range(-1, 5):
            x = x0 + 130*tick
            d.line((x, 95, x, 695), fill=INK if not tick else "#d6dde4", width=3)
            d.text((x, 728), f"{tick*.05:.2f}", anchor="mm", font=font(28), fill=INK)
        for tick in range(-3, 3):
            y = y0 - 120*tick
            d.line((x0-130, y, x0+520, y), fill=INK if not tick else "#d6dde4", width=3)
            d.text((x0-142, y), f"{tick*.05:.2f}", anchor="rm", font=font(28), fill=INK)
        d.text((x0+195, 780), "ΔSSIM", font=font(33), anchor="mm", fill=INK)
        ylabel = Image.new("RGB", (190, 52), "white")
        ImageDraw.Draw(ylabel).text((95, 26), "ΔLPIPS", font=font(33), anchor="mm", fill=INK)
        image.paste(ylabel.transpose(Image.Transpose.ROTATE_90), (x0-300, 300))
        points = []
        for person in common:
            a, b = primary[person, ref], primary[person, "fusion_equal"]
            dx, dy = (float(b[m])-float(a[m]) for m in ("ssim", "lpips"))
            if not (-.05 <= dx <= .20 and -.15 <= dy <= .10):
                raise ValueError("配对差超出坐标轴")
            x, y = x0+2600*dx, y0-2400*dy
            points.append((x, y))
            d.ellipse((x-8, y-8, x+8, y+8), fill=COLORS[j], outline="white", width=2)
        x = mean(p[0] for p in points)
        y = mean(p[1] for p in points)
        d.polygon([(x-15, y), (x, y-15), (x+15, y), (x, y+15)], fill=INK, outline="white", width=2)
    image.save(target)


def comparisons(root: Path, figures: Path, demo: Path, ids: list[str]) -> None:
    scores = json.loads((root / "scored/summary.json").read_bytes())
    source = root / "matrix"
    if (scores["split"] != "test" or scores["seed"] != 42 or
            scores["source_sha256"] != sha256((source / "summary.json").read_bytes()).hexdigest()):
        raise ValueError("需要配套的主种子 42 独立测试结果")
    with (root / "scored/cases.csv").open() as stream:
        records = list(csv.DictReader(stream))
    primary = {(r["id"], r["route"]): r for r in records if r["seed"] in ("", "42")}
    common = scores["with_control"]["common_ids"]
    worst = min(common, key=lambda i: float(primary[i, "fusion"]["ssim"]))
    labels = ["输入", "画师", "CNN", "U-Net", "cGAN", "SD", "LoRA", "融合 .35", "融合 .60"]

    def images(person: str) -> list[Image.Image]:
        folder = source / person
        row = [read(folder / f"{key}.png") for key in ("photo", "artist")]
        for route in ("cnn", "unet", "gan", "sd", "lora", "fusion", "fusion_equal"):
            entry = primary[person, route]
            if entry["filtered"] == "True":
                cell = Image.new("RGB", (204, 256), "#faf5ef")
                ImageDraw.Draw(cell).text((102, 128), "已过滤", font=font(26), anchor="mm", fill=INK)
            else:
                cell = read(folder / f"{route}.png", entry["sha256"])
            row.append(cell)
        return row

    examples, vectors = [], []
    for person in selected_ids(ids, common):
        folder = source / person
        row = images(person)
        examples.append(row)
        svg = (folder / "gan.svg").read_text("utf-8")
        png = resvg_py.svg_to_bytes(svg_string=svg, skip_system_fonts=True)
        vectors.append([row[0], row[4], read(folder / "gan_binary.png"), Image.open(BytesIO(png)).convert("RGB")])
        saved = demo / person
        saved.mkdir()
        for file in ("photo.png", "gan.png", "gan_binary.png", "gan.svg"):
            copyfile(folder / file, saved / file)
    grid(figures / "08-test.png", labels, examples)
    paired_effects(primary, common, figures / "09-paired.png")
    case = images(worst)
    grid(figures / "10-diagnostic.png", ["输入", "画师", "cGAN", "融合 .35", "融合 .60"],
         [[case[i] for i in (0, 1, 4, 7, 8)]])
    grid(figures / "11-vector.png", ["原照片", "cGAN", "二值线稿", "SVG 渲染"], vectors)


def work_trace(outputs: Path, target: Path) -> None:
    """追踪同一已登记验证人物的起稿、成图和三个实际版本。"""
    source = outputs / "m345-val/m-061-01"
    work = outputs / "compose-val/m-061-01/pencil"
    versions = json.loads((work / "project.json").read_bytes())["versions"]
    base, v1, v2, v3 = [read(work / f"{name}.png", record["pixels"])
                        for name, record in zip(("base", "v1", "v2", "v3"), versions, strict=True)]
    if base.tobytes() != read(source / "fs2k-1.png").tobytes():
        raise ValueError("生成与编辑不是同一幅画")
    # 追加操作只改头发；放大前后两次版本差，以显出笔层而非底稿。
    delta = ImageChops.difference(v1, v2).point(lambda p: min(255, 4*p))
    first = [read(source / "Photo.png"), read(source / "gan.png"), base, read(work / "regions.png")]
    grid(target, ["配准照", "结构稿", "精修 V0", "分区与保护"], [first, [v1, v2, v3, delta]],
         second_labels=["V1　160 笔", "V2　180 笔", "V3　缩细并还原背景", "V2 与 V1 差异 ×4"])


def teaser(exps: Path, target: Path, person: str) -> None:
    data = json.loads((exps / "edits-20/run.json").read_bytes())
    goals = [(v["goal"]["length"], v["goal"]["wave_pct"], v["goal"]["below_ears"]) for v in data["designs"]]
    trials = next(r["trials"] for r in data["rows"] if r["frame"] == person)
    row = [read(exps.parent / f"compose-val/{person}/pencil/base.png")]
    for wave, late in ((0, False), (100, False), (100, True)):
        idx = goals.index(("下巴", wave, late))
        row.append(read(exps / f"edits-20/{person}-{idx}-v1.png"))
        if late:
            thin = read(exps / f"edits-20/{person}-{idx}-v2.png")
            changed = np.any(np.asarray(row[-1]) != np.asarray(thin), axis=2)
            if np.count_nonzero(changed) != trials[idx]["inside"]:
                raise ValueError("缩细差异与记录不符")
            row.append(thin)
    # 保持原图不加字。每格同一位置、同一倍率，便于核对发梢和短笔。
    panels = []
    for im in row:
        panel = Image.new("RGB", (384, 752), "white")
        panel.paste(im)
        box = (12, 294, 156, 393)
        panel.paste(im.crop(box).resize((384, 264), Image.Resampling.NEAREST), (0, 488))
        ImageDraw.Draw(panel).rectangle((12, 294, 155, 392), outline=COLORS[0], width=2)
        panels.append(panel)
    grid(target, ["(a) 原素描", "(b) 直发", "(c) 全段波浪", "(d) 耳下起弯", "(e) 同层 ×0.65"], [panels])


def field_view(field: np.ndarray, base: Image.Image) -> Image.Image:
    """预测覆盖率作蓝色透明度，无箭头线段表示半角还原的无向切线。"""
    mass, u, v = field
    if field.shape != (3, 120, 96) or not np.isfinite(field).all() or mass.min() < 0 or mass.max() > 1:
        raise ValueError("结构场维度或取值异常")
    mask = Image.fromarray(np.rint(mass*255).astype(np.uint8)).resize(base.size, Image.Resampling.BILINEAR)
    bg = Image.blend(base.convert("L").convert("RGB"), Image.new("RGB", base.size, "white"), .55)
    image = Image.composite(Image.new("RGB", base.size, COLORS[0]), bg, mask)
    d = ImageDraw.Draw(image)
    for y in range(2, 120, 5):
        for x in range(2, 96, 4):
            if mass[y, x] < .5 or math.hypot(u[y, x], v[y, x]) < .25:
                continue
            angle = .5 * math.atan2(v[y, x], u[y, x])
            dx, dy = 7*math.cos(angle), 7*math.sin(angle)
            cx, cy = 4*x+2, 4*y+2
            d.line((cx-dx, cy-dy, cx+dx, cy+dy), "white", 3)
    return image


def sidehair(exps: Path, figures: Path, person: str) -> None:
    rule = exps / "semantic-16-other"
    source = json.loads((rule / "run.json").read_bytes())
    case = next(r for r in source["rows"] if r["frame"] == person)
    base = read(exps.parent / f"compose-val/{person}/pencil/base.png", case["base_sha256"])
    methods = next(t["methods"] for t in case["trials"] if t["seed"] == 42)
    crops = []
    for key in ("straight", "soft", "wave", "late"):
        guide = read(rule / person / f"{key}.png", case["guides"][key])
        result = read(rule / person / f"{key}-42.png", methods[key]["sha256"])
        crops.append([im.crop((0, 45, 150, 445)).resize((225, 600)) for im in (guide, result)])
    for pair in crops:
        for crop in pair:
            line = ImageDraw.Draw(crop)
            for y, color in ((case["geometry"]["late"]["onset_y"], COLORS[1]),
                             (case["geometry"]["late"]["tip_y"], COLORS[0])):
                y = round((y-45)*1.5)
                line.line((0, y, 23, y), color, 5)
                line.line((201, y, 224, y), color, 5)
    grid(figures / "15-onset.png", ["直发", "轻微波浪", "全段波浪", "耳下起弯"],
         [list(r) for r in zip(*crops)], row_labels=["草稿", "成图"])
    negation = []
    for folder in ("learned-19", "learned-qwen-19"):
        report = json.loads((exps / folder / "run.json").read_bytes())
        cases = next(r["cases"] for r in report["rows"] if r["frame"] == person)
        root = exps / folder / person
        fields = np.load(root / "fields.npy", allow_pickle=False)
        if report["mode"] != "G2" or report["diffusion_seed"] != 42 or len(fields) != len(report["prompts"]):
            raise ValueError("结构场与试画配置不符")
        # 存档按当次提示顺序写出；不能按名称排序或沿用训练集七类的序号。
        inputs = dict(zip(report["prompts"], fields, strict=True))
        results = {k: read(root / f"{k}-result.png", cases[k]["sha256"]) for k in ("straight", "wave", "negated", "late")}
        if folder == "learned-19":
            rows = []
            for k in ("straight", "wave", "late"):
                draft, thin = [read(root / f"{k}-{suffix}.png") for suffix in ("draft", "thin")]
                rows.append([field_view(inputs[k], base), draft, thin, results[k]])
            grid(figures / "05-field.png", ["预测场", "原宽草稿", "改宽草稿", "原宽稿精修"], rows,
                 row_labels=["直发", "全卷", "耳下卷"])
        negation.append([results["straight"], field_view(inputs["negated"], base),
                         results["negated"], results["wave"]])
    grid(figures / "16-negation.png", ["直发参照", "否定句预测场", "否定句成图", "波浪参照"], negation,
         row_labels=["BGE", "Qwen"])


def media_study(exps: Path, figures: Path, person: str) -> None:
    """同一人物的组合设计与单项纹理对照。每列的起稿和成图来自同一次试画。"""
    portraits = exps.parent / "m345-val"
    inputs = json.loads((portraits / "run.json").read_bytes())
    frame = next(r for r in inputs["subjects"] if r["id"] == person)
    root = exps / "23-val"
    report = json.loads((root / "report.json").read_bytes())
    cases = {r["key"]: r for r in report["rows"] if r["frame"] == person}

    def pair(key: str) -> tuple[Image.Image, Image.Image]:
        item = cases[key]
        folder = root / person / key
        source = json.loads((folder / "project.json").read_bytes())["source"]
        if (item["filtered"] or source["frame_id"] != person or source["split"] != "val"
                or source["photo_sha256"] != frame["photo_sha256"]
                or source["generator_sha256"] != inputs["weights"]["gan"][1]
                or source["parser_sha256"] != inputs["parser_sha256"]
                or source["seed"] != 42 or source["strength"] != 0.60):
            raise ValueError(f"跨媒介示例与登记输入或生成条件不符：{key}")
        return read(folder / "initial.png", item["initial"]), read(folder / "base.png", item["final"])

    photo, draft = [read(portraits / person / f"{key}.png", frame["rgb_sha256"][key])
                    for key in ("Photo", "gan")]
    looks = ("look-1", "look-3", "look-4", "look-5", "look-6")
    initial, final = zip(*(pair(k) for k in looks), strict=True)
    grid(figures / "02-media.png", ["原照 / 结构稿", *[cases[k]["text"] for k in looks]],
         [[photo, *initial], [draft, *final]], subtitles=["共享输入", "炭粉颗粒", "飞白", "湿画晕染", "网点底", "放射底"])

    rows = []
    for a, b, left in (("ink", "grain", 92), ("wet", "dry", 0), ("poster", "rays", 0)):
        ja, ia = pair(a)
        jb, ib = pair(b)
        box = (left, 0, left+200, 175)
        rows.append([im.crop(box).resize((400, 350), Image.Resampling.NEAREST) for im in (ja, jb, ia, ib)])
    grid(figures / "14-texture.png", ["起稿 A", "起稿 B", "成图 A", "成图 B"], rows,
         row_labels=["排线 / 炭粉", "湿画 / 飞白", "网点 / 放射"])


def proposals(exps: Path, target: Path) -> None:
    """展示设计示范中的全部 OpenAI 提案，过滤格保留位置，不能改用其他顾问的图。"""
    root = exps / "25-art"
    report = json.loads((root / "report.json").read_bytes())
    records = {(r["frame"], r["text"]): r for r in report["rows"] if r["provider"] == "openai"}
    captions = {
        "我想要一张像秋天傍晚一样安静的画，有一点怀旧，不要太鲜艳，最好让人第一眼看到的是人物，而不是背景。": "秋日晚景",
        "清晨的海面还有寒意": "清晨海面",
        "壁炉旁的火焰照暖了画面": "壁炉暖光",
        "像月光下结冰的湖": "月下冰湖",
        "夜幕下闪亮的赛博都市": "赛博都市",
        "想起竹林深处的凉意": "竹林凉意",
    }
    rows = []
    for person in ("f1-014-01", "m-061-01"):
        row = []
        for text in captions:
            r = records[person, text]
            if r["filtered"]:
                im = Image.new("RGB", (384, 480), "#f1f3f6")
                ImageDraw.Draw(im).text((192, 240), "已过滤", font=font(38), anchor="mm", fill=INK)
            else:
                if not re.fullmatch(r"work-\d{3}", r["trial"]):
                    raise ValueError("未知的设计示例目录")
                im = read(root / r["trial"] / "base.png", r["sha256"])
            row.append(im)
        rows.append(row)
    # 标出实际执行的画种和色板，即使扩散过滤也保留提案。
    designs = []
    for text in captions:
        fields = records["f1-014-01", text]["command"].split("，")
        palette = next(v for v in fields if "配" in v)
        designs.append(f"{fields[0]} · {palette}")
    grid(target, list(captions.values()), rows, subtitles=designs)


def appearance(exps: Path, figures: Path, person: str) -> None:
    rows = []
    for style in ("wash", "comic"):
        row = []
        for palette in ("warm", "cool"):
            folder = exps / f"22-val/m-061-01/{style}-{palette}-full"
            source = json.loads((folder / "project.json").read_bytes())
            row.extend([read(folder / "initial.png"), read(folder / "base.png", source["versions"][0]["pixels"])])
        rows.append(row)
    grid(figures / "13-palette.png", ["暖色起稿", "暖色成图", "冷色起稿", "冷色成图"], rows,
         row_labels=["水彩", "漫画"])
    rows = []
    for style in ("pencil", "watercolor", "comic"):
        folder = exps / f"finish-1/{person}/{style}"
        work = exps.parent / f"compose-val/{person}/{style}"
        versions = json.loads((work / "project.json").read_bytes())["versions"]
        base = read(folder / "original.png", versions[1]["pixels"])
        added = read(folder / "add20.png", versions[2]["pixels"])
        shine = read(folder / "shine.png")
        diff = ImageChops.difference(base, shine)
        if ImageChops.subtract(base, shine).getbbox() or not diff.getbbox():
            raise ValueError("高光并非单向提亮")
        row = [base, added, read(folder / "depth.png"), shine, diff.point(lambda p: min(255, 3*p))]
        rows.append([im.crop((0, 0, 384, 208)) for im in row])
    grid(figures / "17-shine.png", ["原画", "追加 20 笔", "明暗层次", "只加高光", "高光差 ×3"], rows,
         row_labels=["素描", "水彩", "漫画"])


def glaze(exps: Path, figures: Path, person: str) -> None:
    folder = exps / "glaze-29"
    checks = json.loads((folder / "checks.json").read_bytes())
    width = next(r for r in checks["widths"] if r["frame"] == person and r["style"] == "pencil")
    original = read(exps / f"finish-1/{person}/pencil/original.png", width["original"])
    painted, thin, clear, direct = [read(folder / f"{key}.png", width[key]["pixels"])
                                    for key in ("glaze", "thin", "clear", "direct")]
    diff = ImageChops.difference(painted, thin)
    if clear.tobytes() != direct.tobytes() or not diff.getbbox() or ImageChops.subtract(painted, thin).getbbox():
        raise ValueError("图 18 的缩线方向或移除罩染对照不符")
    panels = []
    box = (84, 52, 180, 108)
    for im in (original, painted, thin, clear, diff.point(lambda x: min(255, 7*x))):
        panel = Image.new("RGB", (384, 712), "white")
        panel.paste(im)
        panel.paste(im.crop(box).resize((384, 224), Image.Resampling.NEAREST), (0, 488))
        ImageDraw.Draw(panel).rectangle((84, 52, 179, 107), outline=COLORS[1], width=2)
        panels.append(panel)
    grid(figures / "18-glaze.png", ["素描 · 160 笔", "仅发区罩染", "笔宽 ×0.65", "移除罩染", "改宽差 ×7"], [panels])

    edge = next(r for r in checks["edges"] if r["frame"] == person and r["case"] == "wave-1024")
    crops = [read(folder / f"{key}.png", edge[key]).crop((0, 0, 384, 198))
             for key in ("base", "standard", "tapered")]
    grid(figures / "23-taper.png", ["侧发素描", "常规罩染", "内缘收色"], [crops])


def decomposition(outputs: Path, target: Path) -> None:
    # evaluate_tone 的每格为 64×64 原块的三倍最近邻图，间隔两原像素。
    root = outputs / "e3-tone-final/val-42"
    white, joint, budget = [read(root / f"{key}.png") for key in ("white", "joint", "norm_budget")]
    rows = []
    for y in (1, 2, 3):
        cells = [(budget, 0), (budget, 5), (white, 3), (joint, 3), (budget, 1), (budget, 3)]
        rows.append([im.crop((198*x, 198*y, 198*x+192, 198*y+192)) for im, x in cells])
    grid(target, ["原宽输入", "改宽真值", "固定白底", "联合灰底", "重选关笔", "重选改宽"], rows,
         row_labels=["平行", "交叉", "浅墨"])


def studio(exps: Path, figures: Path, demo: Path) -> None:
    eyes = exps / "26-band"
    stats = {(r["subject"], r["seed"]): r["results"] for r in json.loads((eyes / "report.json").read_bytes())["rows"]}
    strips = []
    for person, seed in [("f1-014-01", 42), ("f1-014-01", 2026), ("m-046-01", 42), ("f-011-01", 42)]:
        images = [read(eyes / person / "initial.png")]
        for stage in ("normal", "gentle", "narrow", "fused"):
            images.append(read(eyes / person / f"{seed}-{stage}.png", stats[person, seed][stage]["sha256"]))
        strips.append([image.crop((32, 155, 352, 327)) for image in images])
    grid(figures / "21-eyes.png", ["起稿", "普通 .60", "轻稿 .45", "窄窗", "宽带补细节"], strips)
    paper = exps / "26-paper-val/m-061-01"
    images = [read(exps / "23-val/m-061-01/poster/initial.png")]
    images.extend(read(paper / f"{key}.png") for key in ("base", "review", "v1", "v2"))
    grid(figures / "22-paper.png", ["网点起稿", "成图 V0", "范围核对", "原范围试画", "含候选试画"], [images])
    person = "m-024-01"
    teaser(exps, figures / "01-teaser.png", person)
    media_study(exps, figures, person)
    proposals(exps, figures / "12-proposals.png")
    sidehair(exps, figures, person)
    appearance(exps, figures, person)
    glaze(exps, figures, person)
    decomposition(exps.parent, figures / "19-tone.png")
    work_trace(exps.parent, figures / "20-trace.png")
    copyfile(exps / "26-rehearsal.html", demo / "refinement.html")


def studio_recording(video: Path, target: Path) -> None:
    """图 C1：上排保留两种工作界面，下排放大同一人像的四幅画。"""
    if not video.is_file() or sha256(video.read_bytes()).hexdigest() != "1640c41a09fa1edcd146a3159db857810f87290327a1948d9a51f4da760bec42":
        raise ValueError("缺少原始 references/演示视频.mp4 或录屏已更换，请重新核对附录选帧")
    # 可变帧率录屏：顺序解码，按实际播放时间取帧，不用平均帧率推算。
    shots = [(0, "取景创作"), (102, "滑动对比"), (9, "复古彩漫"), (58, "冷调素描"),
             (109, "发区罩染"), (147, "水彩成稿")]
    board = Image.new("RGB", (2416, 1700), "white")
    draw = ImageDraw.Draw(board)
    cap = cv2.VideoCapture(str(video))
    try:
        for index, (second, title) in sorted(enumerate(shots), key=lambda item: item[1][0]):
            while cap.grab():
                if cap.get(cv2.CAP_PROP_POS_MSEC) >= second * 1000:
                    break
            else:
                raise ValueError(f"录屏未解码到 {second} 秒")
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"无法读取录屏第 {second} 秒")
            if index < 2:
                x, y, w, h = index * 1216, 0, 1200, 780
                crop = frame[120:1940, 510:3310]
            else:
                x, y, w, h = (index-2) * 608, 880, 592, 740
                crop = frame[322:1617, 797:1833]
            label = f"{second//60:02d}:{second%60:02d}　{title}"
            draw.text((x+w//2, y+39), label, font=font(46), anchor="mm", fill=INK)
            image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            board.paste(image.resize((w, h), Image.Resampling.LANCZOS), (x, y+80))
    finally:
        cap.release()
    board.save(target, dpi=(300, 300))


def render(out: Path, base: Path, exps: Path, ids: list[str]) -> None:
    figures = out / "report/figures"
    figures.mkdir()
    studio_recording(Path(__file__).resolve().parents[4] / "references/演示视频.mp4", figures / "C1-studio.png")
    preview = read(base / "cuhk_preview.png")
    grid(figures / "06-data.png", ["原照片", "配对输入", "画师原图", "监督目标"], [
        [preview.crop((x, y, x+256, y+256)) for x in range(0, 1024, 256)] for y in (22, 300)
    ])
    diagram(out / "report/architecture.svg", figures / "03-architecture.png")
    diagram(out / "report/fusion.svg", figures / "04-fusion.png")
    curves(base / "repro-21", figures / "07-training.png")
    comparisons(base / "test-38", figures, out / "demo", ids)
    copyfile(base / "repro-21/val-report.html", out / "demo/validation.html")
    studio(exps, figures, out / "demo")
