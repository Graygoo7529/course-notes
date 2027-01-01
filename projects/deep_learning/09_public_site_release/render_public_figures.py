"""使用 NASA 发布的肖像 (Eileen M. Collins, S99-00858) 与冻结模型重排公开版全部图版。

严格约束：
- 不读取任何 CUHK / FS2K 真人受试者图像或画师原稿图像；
- 定量曲线与配对散点仅读取数值统计 CSV/JSON；
- 输出至 local/bundle/assets/，静态位图统一保存为高画质 WebP（单图 <= 2 MiB），方法框图保持矢量 SVG。
"""

from __future__ import annotations

import csv
from dataclasses import asdict, replace
from functools import cache
from hashlib import file_digest, sha256
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
from statistics import mean
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont
import torch
from torch.nn import functional as F
from torchvision.transforms.functional import to_pil_image

ROOT = Path(__file__).resolve().parent
DL_ROOT = ROOT.parent
P04 = DL_ROOT / "04_unet_face_cartoon"
P05 = DL_ROOT / "05_final_face_sketch_synthesis"
P06 = DL_ROOT / "06_controllable_portrait_studio"
P07 = DL_ROOT / "07_final_submission"
P08 = DL_ROOT / "08_course_delivery"

sys.path[:0] = [
    str(P05 / "src"),
    str(P06 / "src"),
    str(P06 / "scripts"),
    str(ROOT / ".venv/Lib/site-packages"),
]
import resvg_py

from face_sketch.config import load_experiment_config
from face_sketch.diffusion import load_pipeline as load_sd05_pipeline, portrait as to_portrait05
from face_sketch.evaluation import denormalize_to_unit
from face_sketch.experiment import load_generator as load_gen05, load_split
from face_sketch.postprocess import sketch_to_svg

from portrait_studio import media
from portrait_studio.assets import Canvas
from portrait_studio.capture import capture
from portrait_studio.commands import Request, compile_request
from portrait_studio.drawing import Stroke, render as render_strokes, scale_width
from portrait_studio.hairstyle import Proposal, draw_guide, parse_hair, propose as propose_sidehair, resolve_hair
from portrait_studio.paint import Painter
from portrait_studio.parsing import layer_masks, parse as parse_face
from portrait_studio.planning import Layer
from portrait_studio.stroke_data import strokes as decode_strokes
from portrait_studio.studio import Studio
from portrait_studio.structure import StructureNet, fields as decode_fields

from check_glaze import compare_edge
from check_shapes import rebuild as rebuild_sidehair
from evaluate_shapes import STRENGTH as INPAINT_STRENGTH, composite as composite_inpaint
from evaluate_sidehair import PROMPT as SIDEHAIR_PROMPT
from prepare_structure import features as structure_features
from train_brush import Brush
from train_structure import expand_controls, factors as fit_bge_factors

NASA_PHOTO = P04 / "data/public/eileen_collins.jpg"
NASA_SHA256 = "8365fc4c001f7dab9398664cd37e45cdbdc744cd31de9cb1c3eced41b4432fc9"
DEMO_VIDEO = P08 / "local/课程提交_定稿/02_演示材料/01_纸上画室演示.mp4"
INK = "#172334"
COLORS = ("#006798", "#b8440c", "#554084")


def digest_file(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


@cache
def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("msyh.ttc", size)


def save_webp(image: Image.Image, target: Path, quality: int = 90, *, lossless: bool = False) -> dict:
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, "WEBP", quality=quality, method=6, lossless=lossless)
    size = target.stat().st_size
    if size > 2 * 1024 * 1024:
        raise ValueError(f"单图超过站点 2 MiB 限制：{target.name} ({size} bytes)")
    return {"file": target.name, "width": image.width, "height": image.height, "bytes": size, "sha256": digest_file(target)}


def grid(
    target: Path,
    labels: list[str],
    rows: list[list[Image.Image]],
    *,
    second_labels: list[str] | None = None,
    row_labels: list[str] | None = None,
    subtitles: list[str] | None = None,
    lossless: bool = False,
) -> dict:
    w, h = rows[0][0].size
    gap = 8
    size = min(34, max(18, w // 7))
    header = round(size * 1.75)
    headers = 2 if second_labels else 1
    margin = 0 if not row_labels else round(max(font(size).getlength(s) for s in row_labels)) + gap + 12
    extra = size + gap if subtitles else 0
    canvas = Image.new(
        "RGB",
        (margin + len(labels) * (w + gap) + gap, headers * header + extra + len(rows) * (h + gap) + gap),
        "white",
    )
    d = ImageDraw.Draw(canvas)
    y = 0
    for j, row in enumerate(rows):
        if len(row) != len(labels) or any(im.size != (w, h) for im in row):
            raise ValueError(f"{target.name} 的图像数量或尺寸不一致")
        if j < headers:
            for i, label in enumerate(labels if j == 0 else second_labels or []):
                x = margin + gap + i * (w + gap)
                label_font = font(size)
                if label_font.getlength(label) > w - 4:
                    label_font = font(max(15, round(size * 0.82)))
                d.text((x + w // 2, y + header // 2), label, font=label_font, anchor="mm", fill=INK)
            y += header
            if j == 0 and subtitles:
                subfont = font(max(14, round(0.84 * size)))
                for i, caption in enumerate(subtitles):
                    x = margin + gap + i * (w + gap) + w // 2
                    d.text((x, y + size // 3), caption, font=subfont, anchor="mm", fill="#40566b")
                y += extra
        if row_labels:
            d.text((margin // 2, y + h // 2), row_labels[j], font=font(size), anchor="mm", fill=INK)
        for i, im in enumerate(row):
            canvas.paste(im.convert("RGB"), (margin + gap + i * (w + gap), y))
        y += h + gap
    return save_webp(canvas, target, lossless=lossless)


def draw_glaze_taper(target: Path, pencil: Canvas, proposal: Proposal, wave: Image.Image, labels: np.ndarray) -> dict:
    """图 20 复用侧发实验的建层和内缘对照，不把原发区重新并入侧发选区。"""
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        work = folder / "sidehair"
        result = rebuild_sidehair(
            work, replace(pencil, lock=proposal.lock), wave, proposal.mask, labels,
            proposal.wave, {"sidehair": asdict(proposal.anchors)},
        )
        if "rejected" in result:
            raise ValueError(f"图 20 侧发建层失败：{result['rejected']}")
        studio = Studio(work)
        distance = proposal.anchors.side_distance(wave.width)
        writable = studio.canvas.hair & ~studio.canvas.lock
        if (writable & (~proposal.mask | proposal.lock | (distance < 0))).any():
            raise ValueError("图 20 可写区侵入中央保留带或超出侧发提案")

        # 与验证集相同：在叠笔前比较，逐像素核对选区外和距内界至少半个眼距处。
        checks = compare_edge(studio, folder)
        panels = []
        for name in ("base", "standard", "tapered"):
            with Image.open(folder / f"{name}.png") as image:
                panels.append(image.crop((0, 0, wave.width, 198)))
        if not np.any(np.asarray(panels[1]) != np.asarray(panels[2])):
            raise ValueError("图 20 裁剪窗口内没有可见的收色差异")
        record = grid(target, ["侧发素描", "常规罩染", "内缘收色"], [panels], lossless=True)
        return {**record, "edge_check": checks}


def draw_curves(root: Path, target: Path) -> dict:
    history = {}
    for key, n in (("cnn", 40), ("unet-gn", 40), ("gan-gn", 24), ("lora", 500)):
        with (root / key / "history.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != n:
            raise ValueError(f"{key} 训练日志记录不完整")
        history[key] = {k: [float(r[k]) for r in rows] for k in rows[0]}

    image = Image.new("RGB", (1740, 1010), "white")
    d = ImageDraw.Draw(image)

    def panel(i: int, title: str, low: float, high: float, lines: dict[str, list[float]], step: int = 1) -> None:
        x, y = 111 + i % 2 * 870, 115 + i // 2 * 505
        w, h = 705, 316
        d.text((x, y - 98), title, font=font(32), fill=INK)
        end = max(map(len, lines.values()))
        for k in range(5):
            top = y + h * k / 4
            d.line((x, top, x + w, top), fill="#ccd7dd", width=2)
            d.text((x - 12, top), f"{high - (high - low) * k / 4:.3f}", font=font(25), fill=INK, anchor="rm")
        for tick in [1, *[round(end * n / 4) for n in range(1, 5)]]:
            d.text((x + w * (tick - 1) / (end - 1), y + h + 25), str(tick * step), font=font(25), anchor="mm", fill=INK)
        for j, (name, values) in enumerate(lines.items()):
            d.text((x + 215 * j, y - 50), name, font=font(27), fill=COLORS[j])
            d.line(
                [(x + w * k / (end - 1), y + h * (high - v) / (high - low)) for k, v in enumerate(values)],
                width=5,
                fill=COLORS[j],
                joint="curve",
            )

    gan = history["gan-gn"]
    noise = history["lora"]["noise_mse"]
    panel(0, "(a) 验证 SSIM  /  轮", 0.69, 0.75, {"CNN": history["cnn"]["val_ssim"], "U-Net": history["unet-gn"]["val_ssim"], "cGAN": gan["val_ssim"]})
    panel(1, "(b) 生成器总损失  /  续训轮", 7, 10, {"G 总损失": gan["g"]})
    panel(2, "(c) 局部对抗  /  续训轮", 0.12, 0.32, {"判别器 D": gan["d"], "G 对抗项": gan["adv"]})
    panel(3, "(d) LoRA 噪声 MSE  /  更新步", 0, 0.32, {"每 20 步均值": [mean(noise[i : i + 20]) for i in range(0, len(noise), 20)]}, 20)
    return save_webp(image, target)


def draw_paired_effects(test_root: Path, target: Path) -> dict:
    scores = json.loads((test_root / "scored/summary.json").read_bytes())
    with (test_root / "scored/cases.csv").open(encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    primary = {(r["id"], r["route"]): r for r in records if r["seed"] in ("", "42")}
    common = scores["with_control"]["common_ids"]

    image = Image.new("RGB", (1840, 815), "white")
    d = ImageDraw.Draw(image)
    for j, (ref, title) in enumerate((("lora", "(a) 固定强度 0.60：照片 → 结构稿"), ("fusion", "(b) 固定结构稿：0.35 → 0.60"))):
        x0, y0 = j * 920 + 310, 335
        d.text((x0 + 200, 38), title, anchor="mm", font=font(36), fill=INK)
        for tick in range(-1, 5):
            x = x0 + 130 * tick
            d.line((x, 95, x, 695), fill=INK if not tick else "#d6dde4", width=3)
            d.text((x, 728), f"{tick * 0.05:.2f}", anchor="mm", font=font(28), fill=INK)
        for tick in range(-3, 3):
            y = y0 - 120 * tick
            d.line((x0 - 130, y, x0 + 520, y), fill=INK if not tick else "#d6dde4", width=3)
            d.text((x0 - 142, y), f"{tick * 0.05:.2f}", anchor="rm", font=font(28), fill=INK)
        d.text((x0 + 195, 780), "ΔSSIM", font=font(33), anchor="mm", fill=INK)
        ylabel = Image.new("RGB", (190, 52), "white")
        ImageDraw.Draw(ylabel).text((95, 26), "ΔLPIPS", font=font(33), anchor="mm", fill=INK)
        image.paste(ylabel.transpose(Image.Transpose.ROTATE_90), (x0 - 300, 300))
        points = []
        for person in common:
            a, b = primary[person, ref], primary[person, "fusion_equal"]
            dx, dy = (float(b[m]) - float(a[m]) for m in ("ssim", "lpips"))
            x, y = x0 + 2600 * dx, y0 - 2400 * dy
            points.append((x, y))
            d.ellipse((x - 8, y - 8, x + 8, y + 8), fill=COLORS[j], outline="white", width=2)
        mx, my = mean(p[0] for p in points), mean(p[1] for p in points)
        d.polygon([(mx - 15, my), (mx, my - 15), (mx + 15, my), (mx, my + 15)], fill=INK, outline="white", width=2)
    return save_webp(image, target)


def draw_decomposition(outputs: Path, target: Path) -> dict:
    root = outputs / "e3-tone-final/val-42"
    white, joint, budget = [Image.open(root / f"{key}.png").convert("RGB") for key in ("white", "joint", "norm_budget")]
    rows = []
    for y in (1, 2, 3):
        cells = [(budget, 0), (budget, 5), (white, 3), (joint, 3), (budget, 1), (budget, 3)]
        rows.append([im.crop((198 * x, 198 * y, 198 * x + 192, 198 * y + 192)) for im, x in cells])
    return grid(
        target,
        ["原宽输入", "改宽真值", "固定白底", "联合灰底", "重选关笔", "重选改宽"],
        rows,
        row_labels=["平行", "交叉", "浅墨"],
    )


def field_view(field: np.ndarray, base: Image.Image) -> Image.Image:
    mass, u, v = field
    mask = Image.fromarray(np.rint(mass * 255).astype(np.uint8)).resize(base.size, Image.Resampling.BILINEAR)
    bg = Image.blend(base.convert("L").convert("RGB"), Image.new("RGB", base.size, "white"), 0.55)
    image = Image.composite(Image.new("RGB", base.size, COLORS[0]), bg, mask)
    d = ImageDraw.Draw(image)
    for y in range(2, 120, 5):
        for x in range(2, 96, 4):
            if mass[y, x] < 0.5 or math.hypot(u[y, x], v[y, x]) < 0.25:
                continue
            angle = 0.5 * math.atan2(v[y, x], u[y, x])
            dx, dy = 7 * math.cos(angle), 7 * math.sin(angle)
            cx, cy = 4 * x + 2, 4 * y + 2
            d.line((cx - dx, cy - dy, cx + dx, cy + dy), "white", 3)
    return image


def pen_layer(brush: Brush, field: torch.Tensor) -> tuple[Stroke, ...]:
    offsets = ((0, 0), (1, 4), (2, 2), (3, 6))
    batch = torch.stack([F.pad(field, (0, dx, 0, dy))[:, dy:, dx:] for dx, dy in offsets])
    slots = brush(batch).detach().cpu().numpy()
    layer = []
    for scene, (dx, dy) in zip(slots, offsets, strict=True):
        for line in decode_strokes(scene):
            path = tuple(((x + dx) * 4, (y + dy) * 4) for x, y in line.points)
            layer.append(Stroke(f"{dx}:{line.id}", path, line.width * 1.25, 0.32))
    return tuple(layer)


def draw_brush_pair(base: np.ndarray, field: torch.Tensor, mask: np.ndarray, brush: Brush) -> tuple[np.ndarray, np.ndarray, int]:
    h, w = mask.shape
    mass = cv2.resize(field[0].cpu().numpy(), (w, h))
    shade = (mass * mask)[..., None]
    paper = np.rint(base * (1 - shade) + np.minimum(base, 124) * shade).astype(np.uint8)
    inside = mask & (mass >= 0.45)
    layer = pen_layer(brush, field)
    cx_ok = sum(
        1
        for s in layer
        if 0 <= round(mean(p[0] for p in s.points)) < w
        and 0 <= round(mean(p[1] for p in s.points)) < h
        and inside[round(mean(p[1] for p in s.points)), round(mean(p[0] for p in s.points))]
    )
    original = render_strokes(paper, layer, writable=inside)
    thin = render_strokes(paper, scale_width(layer, 0.65), writable=inside)
    return original, thin, cx_ok


CANDIDATE_SEEDS = (42, 1024, 2026, 3407, 7, 19, 29, 73, 101, 256, 512, 999)


def generate_unfiltered(pipe, initial: Image.Image, recipe: media.Recipe, direction=None, seeds=CANDIDATE_SEEDS, *, allow_filtered_card: bool = False) -> tuple[Image.Image, int | None]:
    for s in seeds:
        old = media.SEED
        try:
            setattr(media, "SEED", s)
            im = media.generate(pipe, initial, recipe, direction=direction)
            if im is not None:
                return im, s
        finally:
            setattr(media, "SEED", old)
    if allow_filtered_card:
        card = Image.new("RGB", (384, 480), "#f1f3f6")
        ImageDraw.Draw(card).text((192, 240), "已过滤", font=font(38), anchor="mm", fill=INK)
        return card, None
    raise RuntimeError(f"所有候选种子均触发过滤：{recipe}")


def inpaint_unfiltered(inpaint_pipe, initial: np.ndarray, mask: np.ndarray, prompt: str, seeds=CANDIDATE_SEEDS) -> tuple[np.ndarray, int]:
    for s in seeds:
        result = inpaint_pipe(
            image=Image.fromarray(initial),
            mask_image=Image.fromarray(mask).convert("L"),
            prompt=prompt,
            negative_prompt=media.NEGATIVE,
            height=480,
            width=384,
            strength=INPAINT_STRENGTH,
            num_inference_steps=media.STEPS,
            guidance_scale=media.GUIDANCE,
            generator=torch.Generator(device=inpaint_pipe.device).manual_seed(s),
        )
        if result.nsfw_content_detected and not result.nsfw_content_detected[0]:
            return np.array(result.images[0]), s
    raise RuntimeError("局部重绘所有候选种子均被过滤")


@torch.inference_mode()
def main() -> None:
    if digest_file(NASA_PHOTO) != NASA_SHA256:
        raise ValueError("NASA 演示肖像 SHA-256 校验失败")
    if not DEMO_VIDEO.is_file():
        raise FileNotFoundError(f"缺少已裁切无音轨录屏：{DEMO_VIDEO}")

    bundle = ROOT / "local/bundle"
    assets = bundle / "assets"
    work_tmp = ROOT / "local/work"
    if assets.exists():
        shutil.rmtree(assets)
    if work_tmp.exists():
        shutil.rmtree(work_tmp)
    assets.mkdir(parents=True)
    work_tmp.mkdir(parents=True)

    manifest_records: list[dict] = []

    # 0. 复制顶栏无音轨演示视频与两张矢量方法框图
    video_target = assets / "paper-studio-demo.mp4"
    shutil.copyfile(DEMO_VIDEO, video_target)
    manifest_records.append({
        "file": video_target.name,
        "bytes": video_target.stat().st_size,
        "sha256": digest_file(video_target),
    })

    for src_name, dst_name in (("architecture.svg", "fig-03-architecture.svg"), ("fusion.svg", "fig-04-training-fusion.svg")):
        dst = assets / dst_name
        shutil.copyfile(P07 / "report" / src_name, dst)
        manifest_records.append({"file": dst.name, "bytes": dst.stat().st_size, "sha256": digest_file(dst)})

    # 1. 非人像定量与合成图（图 6 训练动态、图 8 配对效应、图 17 灰底分解）
    print("[1/6] 生成非人像定量与合成图版...", flush=True)
    manifest_records.append(draw_curves(P05 / "outputs/repro-21", assets / "fig-06-training-dynamics.webp"))
    manifest_records.append(draw_paired_effects(P05 / "outputs/test-38", assets / "fig-08-paired-effects.webp"))
    manifest_records.append(draw_decomposition(P06 / "outputs", assets / "fig-17-tone-decomposition.webp"))

    # 2. 第 5 节：配对模型 7 路线 + 矢量化（图 7 与 图 9）
    print("[2/6] 在 NASA 公开肖像上运行第 5 节七条主生成路线与矢量化...", flush=True)
    detector = P06 / "checkpoints/yunet/face_detection_yunet_2023mar.onnx"
    cap = capture(NASA_PHOTO, detector)
    cfg05 = load_experiment_config(P05 / "configs/default.toml")
    paths05 = replace(cfg05.paths, splits_manifest=P05 / cfg05.paths.splits_manifest)
    _, split05 = load_split(replace(cfg05, paths=paths05))
    content_crop = (26, 0, 230, 256)

    photo_square = Image.new("RGB", (256, 256), "white")
    photo_square.paste(cap.image.resize((204, 256), Image.Resampling.BICUBIC), (26, 0))
    photo_204 = cap.image.resize((204, 256), Image.Resampling.BICUBIC)

    paired_imgs: dict[str, Image.Image] = {}
    paired_squares: dict[str, Image.Image] = {}
    for route, folder in (("cnn", "cnn"), ("unet", "unet-gn"), ("gan", "gan-gn")):
        gen = load_gen05(P05 / f"outputs/repro-21/{folder}/best.pt", cfg05, split05, route).cuda().eval()
        sq = to_pil_image(denormalize_to_unit(gen(cap.tensor().cuda()))[0])
        paired_squares[route] = sq
        paired_imgs[route] = sq.crop(content_crop).convert("RGB")
        del gen
    torch.cuda.empty_cache()

    # SD 1.5 + CUHK LoRA 路线
    from diffusers import DPMSolverMultistepScheduler

    pipe05 = load_sd05_pipeline(replace(cfg05.diffusion, local_model_dir=P05 / "checkpoints/sd15"))
    pipe05.scheduler = DPMSolverMultistepScheduler.from_config(pipe05.scheduler.config)
    pipe05.load_lora_weights(
        str(P05 / "outputs/repro-21/lora"),
        weight_name="pytorch_lora_weights.safetensors",
        local_files_only=True,
    )
    pipe05.to("cuda")

    def run_sd05(src_sq: Image.Image, strength: float, use_lora: bool) -> Image.Image:
        if use_lora:
            pipe05.enable_lora()
        else:
            pipe05.disable_lora()
        for s in CANDIDATE_SEEDS:
            res = pipe05(
                prompt=cfg05.diffusion.prompt_template,
                image=to_portrait05(src_sq),
                strength=strength,
                generator=torch.Generator(device="cuda").manual_seed(s),
                num_inference_steps=cfg05.diffusion.num_inference_steps,
                guidance_scale=cfg05.diffusion.guidance_scale,
            )
            if res.nsfw_content_detected and not res.nsfw_content_detected[0]:
                return res.images[0].convert("L").resize((204, 256), Image.Resampling.LANCZOS).convert("RGB")
        raise RuntimeError("05 扩散路线过滤")

    photo_gray_sq = photo_square.convert("L")
    sd_plain = run_sd05(photo_gray_sq, 0.60, False)
    sd_lora = run_sd05(photo_gray_sq, 0.60, True)
    sd_fus35 = run_sd05(paired_squares["gan"], 0.35, True)
    sd_fus60 = run_sd05(paired_squares["gan"], 0.60, True)
    del pipe05
    torch.cuda.empty_cache()

    manifest_records.append(
        grid(
            assets / "fig-07-sketch-routes.webp",
            ["配准原照", "Res-FCN", "门控 U-Net", "cGAN", "照片 → SD", "照片 → LoRA", "融合 .35", "融合 .60"],
            [[photo_204, paired_imgs["cnn"], paired_imgs["unet"], paired_imgs["gan"], sd_plain, sd_lora, sd_fus35, sd_fus60]],
        )
    )

    gan_gray = paired_imgs["gan"].convert("L")
    vec = sketch_to_svg(np.asarray(gan_gray), cfg05.vectorize)
    svg_png = Image.open(BytesIO(resvg_py.svg_to_bytes(svg_string=vec.svg_text, skip_system_fonts=True))).convert("RGB")
    manifest_records.append(
        grid(
            assets / "fig-09-vector-output.webp",
            ["配准原照", "cGAN 灰稿", "二值线稿", "贝塞尔 SVG 渲染"],
            [[photo_204, paired_imgs["gan"], Image.fromarray(vec.binary_lineart).convert("RGB"), svg_png]],
        )
    )

    # 3. 复用已核验的 23-public / 22-public / 26-paper-public eileen_collins 实验图（图 2、图 11、图 12、图 19）
    print("[3/6] 组装跨媒介共享结构、色板、纹理对应与漫画底纹恢复图版...", flush=True)
    exps06 = P06 / "outputs/experiments"
    painter = Painter(P05, P04 / "models/unet/model.pth")
    prepared = painter.prepare(cap)
    painter.pipe = media.load_pipeline(P05)

    r23 = json.loads((exps06 / "23-public/report.json").read_bytes())
    cases23 = {r["key"]: r for r in r23["rows"] if r["frame"] == "eileen_collins"}
    ec23_dir = exps06 / "23-public/eileen_collins"

    def pair23(key: str) -> tuple[Image.Image, Image.Image]:
        folder = ec23_dir / key
        return Image.open(folder / "initial.png").convert("RGB"), Image.open(folder / "base.png").convert("RGB")

    looks = ("look-0", "look-3", "look-4", "look-5", "look-6")
    inits, finals = zip(*(pair23(k) for k in looks), strict=True)
    manifest_records.append(
        grid(
            assets / "fig-02-cross-media.webp",
            ["原照 / 结构稿", *[cases23[k]["text"] for k in looks]],
            [[prepared.photo, *inits], [prepared.draft.convert("RGB"), *finals]],
            subtitles=["共享输入", "交叉排线", "水彩飞白", "湿画晕染", "网点底", "放射底"],
        )
    )

    tex_rows = []
    for a, b, left in (("ink", "grain", 92), ("wet", "dry", 0), ("poster", "rays", 0)):
        ja, ia = pair23(a)
        jb, ib = pair23(b)
        box = (left, 0, left + 200, 175)
        tex_rows.append([im.crop(box).resize((400, 350), Image.Resampling.NEAREST) for im in (ja, jb, ia, ib)])
    manifest_records.append(
        grid(
            assets / "fig-12-texture-transfer.webp",
            ["起稿 A", "起稿 B", "成图 A", "成图 B"],
            tex_rows,
            row_labels=["排线 / 炭粉", "湿画 / 飞白", "网点 / 放射"],
        )
    )

    pal_rows = []
    for style in ("wash", "comic"):
        row = []
        for pal in ("warm", "cool"):
            folder = exps06 / f"22-public/eileen_collins/{style}-{pal}-full"
            row.extend([Image.open(folder / "initial.png").convert("RGB"), Image.open(folder / "base.png").convert("RGB")])
        pal_rows.append(row)
    manifest_records.append(
        grid(
            assets / "fig-11-palette-control.webp",
            ["暖色起稿", "暖色成图", "冷色起稿", "冷色成图"],
            pal_rows,
            row_labels=["水彩", "漫画"],
        )
    )

    paper_ec = exps06 / "26-paper-public/eileen_collins"
    paper_imgs = [Image.open(ec23_dir / "poster/initial.png").convert("RGB")]
    paper_imgs.extend(Image.open(paper_ec / f"{k}.png").convert("RGB") for k in ("base", "review", "v1", "v2"))
    manifest_records.append(
        grid(
            assets / "fig-19-comic-paper.webp",
            ["网点起稿", "成图 V0", "范围核对", "原范围试画", "含候选试画"],
            [paper_imgs],
        )
    )

    # 4. 图 10：六句自然语言氛围提案在 eileen_collins 上的本地成图
    print("[4/6] 生成六句意境提案在公开肖像上的绘制结果...", flush=True)
    art25 = json.loads((exps06 / "25-art/report.json").read_bytes())
    openai_cmds = {
        r["text"]: r["command"]
        for r in art25["rows"]
        if r["provider"] == "openai" and r["frame"] == "f1-014-01"
    }
    proposal_captions = [
        ("我想要一张像秋天傍晚一样安静的画，有一点怀旧，不要太鲜艳，最好让人第一眼看到的是人物，而不是背景。", "秋日晚景"),
        ("清晨的海面还有寒意", "清晨海面"),
        ("壁炉旁的火焰照暖了画面", "壁炉暖光"),
        ("像月光下结冰的湖", "月下冰湖"),
        ("夜幕下闪亮的赛博都市", "赛博都市"),
        ("想起竹林深处的凉意", "竹林凉意"),
    ]
    prop_imgs = []
    prop_subs = []
    for text, _ in proposal_captions:
        cmd = openai_cmds[text]
        req = compile_request(cmd, 0)
        recipe, init_im = prepared.compose(req)
        gen_im, _ = generate_unfiltered(painter.pipe, init_im, recipe, direction=req.direction, allow_filtered_card=True)
        prop_imgs.append(gen_im)
        fields_cmd = cmd.split("，")
        pal_label = next((v for v in fields_cmd if "配" in v), fields_cmd[1])
        prop_subs.append(f"{fields_cmd[0]} · {pal_label}")
    manifest_records.append(
        grid(
            assets / "fig-10-language-proposals.webp",
            [title for _, title in proposal_captions],
            [prop_imgs],
            subtitles=prop_subs,
        )
    )

    # 5. 建立三媒介 Studio 作品（素描、水彩、漫画），生成图 15、图 16、图 18
    print("[5/6] 构建三媒介持久笔层工程，生成高光、水彩罩染去色与连续版本图版...", flush=True)
    studios: dict[str, Studio] = {}
    for style_key, cmd in (
        ("pencil", "铅笔素描，明暗柔和，简化细节，交叉排线"),
        ("watercolor", "透明水彩，湖蓝配珊瑚，湿画晕染"),
        ("comic", "彩色漫画，松绿配朱红，铺满底色，网点底"),
    ):
        req = compile_request(cmd, 0)
        recipe, init_im = prepared.compose(req)
        gen_im, used_seed = generate_unfiltered(painter.pipe, init_im, recipe, direction=req.direction)
        mix = 0.30 if recipe.prompt == "comic" else 0.50
        direct = parse_face(painter.parser, gen_im)
        mixed = parse_face(painter.parser, Image.blend(prepared.photo, gen_im, mix))
        hair, lock, background, info = layer_masks(gen_im, prepared.labels, direct, mixed)
        if not info["ready"]:
            raise RuntimeError(f"{style_key} 可写发区定位未就绪：{info}")
        source_meta = {
            **prepared.source,
            "region_source": "photo-mix-background-v2",
            "medium": recipe.prompt,
            "style": req.style,
            "seed": used_seed,
            "usage": "non-commercial research demonstration (NASA S99-00858)",
        }
        canvas_obj = Canvas(np.array(gen_im), hair, lock, source_meta, background, None)
        st_dir = work_tmp / f"studio-{style_key}"
        st = Studio.create(st_dir, canvas_obj, min_strokes=0)
        overlay = canvas_obj.base.copy()
        overlay[background] = [170, 201, 245]
        overlay[hair] = [43, 187, 155]
        overlay[lock] = [230, 55, 75]
        Image.fromarray(overlay).save(st.root / "regions.png")
        studios[style_key] = st

    # 图 18：原发型上的连续修改（素描 V0 -> V1 160笔+背景留白 -> V2 追加20笔 -> V3 缩细35%并恢复原背景）
    st_trace = Studio(shutil.copytree(studios["pencil"].root, work_tmp / "trace-pencil"))
    base_v0 = Image.fromarray(st_trace.current_image())
    p1 = st_trace.preview_text("头发画160笔，背景留白", 0)
    r1 = st_trace.confirm(p1["id"])
    st_trace = Studio(st_trace.root)
    v1_im = Image.fromarray(st_trace.current_image())

    p2 = st_trace.preview_text("头发再加20笔", r1)
    r2 = st_trace.confirm(p2["id"])
    st_trace = Studio(st_trace.root)
    v2_im = Image.fromarray(st_trace.current_image())

    p3 = st_trace.preview_text("把这些发丝画细35%，位置和间距不变，恢复原背景", r2)
    st_trace.confirm(p3["id"])
    st_trace = Studio(st_trace.root)
    v3_im = Image.fromarray(st_trace.current_image())

    delta_v12 = ImageChops.difference(v1_im, v2_im).point(lambda p: min(255, 4 * p))
    manifest_records.append(
        grid(
            assets / "fig-18-version-trace.webp",
            ["配准照", "结构稿", "精修 V0", "分区与保护"],
            [
                [prepared.photo, prepared.draft.convert("RGB"), base_v0, Image.open(st_trace.root / "regions.png").convert("RGB")],
                [v1_im, v2_im, v3_im, delta_v12],
            ],
            second_labels=["V1　160 笔", "V2　180 笔", "V3　缩细并还原背景", "V2 与 V1 差异 ×4"],
        )
    )

    # 图 15：三媒介高光、明暗层次与追加 20 笔对照
    shine_rows = []
    for style_key, n_init in (("pencil", 160), ("watercolor", 120), ("comic", 120)):
        st_m = Studio(shutil.copytree(studios[style_key].root, work_tmp / f"shine-{style_key}"))
        n_build = min(n_init, len(st_m.bank) - 25)
        pm = st_m.preview_text(f"头发画{n_build}笔", 0)
        rm = st_m.confirm(pm["id"])
        st_m = Studio(st_m.root)
        orig_m = Image.fromarray(st_m.current_image())

        st_m.preview_text("头发再加20笔", rm)
        added_m = Image.open(st_m.root / "preview.png").convert("RGB")

        st_m.preview_text("头发更有层次", rm)
        depth_m = Image.open(st_m.root / "preview.png").convert("RGB")

        st_m.preview_text("头发更有光泽", rm)
        shine_m = Image.open(st_m.root / "preview.png").convert("RGB")

        diff_m = ImageChops.difference(orig_m, shine_m).point(lambda p: min(255, 3 * p))
        shine_rows.append([im.crop((0, 0, 384, 208)) for im in (orig_m, added_m, depth_m, shine_m, diff_m)])
    manifest_records.append(
        grid(
            assets / "fig-15-media-shine.webp",
            ["原画", "追加 20 笔", "明暗层次", "只加高光", "高光差 ×3"],
            shine_rows,
            row_labels=["素描", "水彩", "漫画"],
        )
    )

    # 图 16：素描上的水彩罩染 -> 缩细 35% -> 移除罩染 == 直接缩线 逐像素一致核验
    st_glaze = Studio(shutil.copytree(studios["pencil"].root, work_tmp / "glaze-pencil"))
    pg0 = st_glaze.preview_text("头发画160笔", 0)
    rg1 = st_glaze.confirm(pg0["id"])
    st_glaze = Studio(st_glaze.root)
    g_orig = Image.fromarray(st_glaze.current_image())

    pg1 = st_glaze.preview_text("只把头发画成水彩罩染，笔数不变，眼睛不要动", rg1)
    rg2 = st_glaze.confirm(pg1["id"])
    st_glaze = Studio(st_glaze.root)
    g_painted = Image.fromarray(st_glaze.current_image())

    pg2 = st_glaze.preview_text("画细35%", rg2)
    rg3 = st_glaze.confirm(pg2["id"])
    st_glaze = Studio(st_glaze.root)
    g_thin = Image.fromarray(st_glaze.current_image())

    pg3 = st_glaze.preview_text("去掉发束效果", rg3)
    st_glaze.confirm(pg3["id"])
    st_glaze = Studio(st_glaze.root)
    g_clear = Image.fromarray(st_glaze.current_image())

    st_glaze.checkout(rg1)
    pg_dir = st_glaze.preview_text("画细35%", rg1)
    st_glaze.confirm(pg_dir["id"])
    st_glaze = Studio(st_glaze.root)
    g_direct = Image.fromarray(st_glaze.current_image())

    if g_clear.tobytes() != g_direct.tobytes():
        raise AssertionError("移除水彩罩染后与直接缩线并非逐像素一致！")
    print("  [核验通过] 移除水彩罩染后与直接缩线逐像素 100% 一致！", flush=True)

    g_diff = ImageChops.difference(g_painted, g_thin).point(lambda x: min(255, 7 * x))
    g_box = (84, 62, 180, 118)
    g_panels = []
    for im in (g_orig, g_painted, g_thin, g_clear, g_diff):
        panel = Image.new("RGB", (384, 712), "white")
        panel.paste(im)
        panel.paste(im.crop(g_box).resize((384, 224), Image.Resampling.NEAREST), (0, 488))
        ImageDraw.Draw(panel).rectangle((g_box[0], g_box[1], g_box[2] - 1, g_box[3] - 1), outline=COLORS[1], width=2)
        g_panels.append(panel)
    manifest_records.append(
        grid(
            assets / "fig-16-watercolor-glaze.webp",
            ["素描 · 160 笔", "仅发区罩染", "笔宽 ×0.65", "移除罩染", "改宽差 ×7"],
            [g_panels],
        )
    )

    # 6. 侧发结构预测、正向画笔、几何起弯对照、否定句读出与内缘收色（图 1、图 5、图 13、图 14、图 20）
    print("[6/6] 运行侧发条件结构网络、正向画笔与局部重绘对照...", flush=True)
    from diffusers import StableDiffusionInpaintPipeline

    inpaint_pipe = StableDiffusionInpaintPipeline.from_pipe(painter.pipe)
    inpaint_pipe.set_progress_bar_config(disable=True)
    inpaint_pipe.enable_lora()
    inpaint_pipe.set_adapters(["fs2k-1"], adapter_weights=[media.WEIGHT])

    pencil_canvas = studios["pencil"].canvas
    base_rgb = pencil_canvas.base
    base_pil = Image.fromarray(base_rgb)

    # 准备 9 通道空间输入与侧发允许窗口
    x_feat, head_lm, allowed_side = structure_features(np.asarray(base_pil.convert("L")), prepared.labels)
    yy, xx = np.indices(prepared.labels.shape)
    de = head_lm.eye_span
    side_mask = (
        allowed_side
        & ~pencil_canvas.lock
        & (yy >= head_lm.crown)
        & (yy < head_lm.chin + 0.23 * de)
        & (xx > head_lm.left - 0.86 * de)
        & (xx < head_lm.right + 0.86 * de)
    )
    x_tensor = torch.tensor(x_feat[None], device="cuda")

    brush = Brush().cuda().eval()
    brush.load_state_dict(torch.load(exps06 / "brush-19/supervised-42.pt", map_location="cpu", weights_only=True))

    # 图 1：核对后三因子 + G1-42 + 监督 Brush（直发 / 全段波浪 / 耳下起弯 / 同层 ×0.65）
    g1 = StructureNet().cuda().eval()
    g1.load_state_dict(torch.load(exps06 / "factor-bge-19/G1-42.pt", map_location="cpu", weights_only=True))
    teaser_factors = torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]], device="cuda")
    teaser_fields = decode_fields(g1(x_tensor.expand(3, -1, -1, -1), expand_controls(teaser_factors)))

    teaser_imgs = [base_pil]
    stroke_count_late = 0
    for idx_f in range(3):
        orig_b, thin_b, n_st = draw_brush_pair(base_rgb, teaser_fields[idx_f], side_mask, brush)
        teaser_imgs.append(Image.fromarray(orig_b))
        if idx_f == 2:
            stroke_count_late = n_st
            teaser_imgs.append(Image.fromarray(thin_b))
    print(f"  [图 1] 耳下起弯有效落笔数：{stroke_count_late}", flush=True)

    t_box = (12, 286, 156, 385)
    t_panels = []
    for im in teaser_imgs:
        panel = Image.new("RGB", (384, 752), "white")
        panel.paste(im)
        panel.paste(im.crop(t_box).resize((384, 264), Image.Resampling.NEAREST), (0, 488))
        ImageDraw.Draw(panel).rectangle((t_box[0], t_box[1], t_box[2] - 1, t_box[3] - 1), outline=COLORS[0], width=2)
        t_panels.append(panel)
    manifest_records.append(
        grid(
            assets / "fig-01-sidehair-teaser.webp",
            ["(a) 原素描", "(b) 直发", "(c) 全段波浪", "(d) 耳下起弯", "(e) 同层 ×0.65"],
            [t_panels],
        )
    )

    # 图 5 & 图 14：G2-42 + BGE 读出 vs Qwen 对比读出
    g2 = StructureNet().cuda().eval()
    g2.load_state_dict(torch.load(exps06 / "factor-bge-19/G2-42.pt", map_location="cpu", weights_only=True))

    with np.load(exps06 / "structure-text-19/bge.npz") as z:
        bge_vecs = {k: torch.tensor(z[k], device="cuda") for k in ("train", "fresh", "negation")}
    bge_ctrl = fit_bge_factors(bge_vecs)
    # straight: train[0, 0], wave: train[0, 2], late: fresh[0, 3], negated: negation[0, 0]
    bge_four = torch.stack([
        bge_ctrl["train"][0, 0],
        bge_ctrl["train"][0, 2],
        bge_ctrl["fresh"][0, 3],
        bge_ctrl["negation"][0, 0],
    ])
    bge_fields = decode_fields(g2(x_tensor.expand(4, -1, -1, -1), bge_four))
    bge_fields_np = bge_fields.cpu().numpy()

    fig5_rows = []
    bge_inpainted: dict[str, Image.Image] = {}
    for idx_k, key_name in enumerate(("straight", "wave", "late", "negated")):
        orig_b, thin_b, _ = draw_brush_pair(base_rgb, bge_fields[idx_k], side_mask, brush)
        gen_arr, _ = inpaint_unfiltered(inpaint_pipe, orig_b, side_mask, SIDEHAIR_PROMPT)
        comp_rgb = composite_inpaint(base_rgb, gen_arr, side_mask, pencil_canvas.lock)
        comp_im = Image.fromarray(comp_rgb)
        bge_inpainted[key_name] = comp_im
        if key_name != "negated":
            fig5_rows.append([field_view(bge_fields_np[idx_k], base_pil), Image.fromarray(orig_b), Image.fromarray(thin_b), comp_im])
    manifest_records.append(
        grid(
            assets / "fig-05-structure-field.webp",
            ["预测场", "原宽草稿", "改宽草稿", "原宽稿精修"],
            fig5_rows,
            row_labels=["直发", "全卷", "耳下卷"],
        )
    )

    probe_json = json.loads((exps06 / "qwen-probe-19/probe.json").read_bytes())
    q_factors = torch.tensor(probe_json["runs"]["contrast"]["factors"], device="cuda")
    # indices in probe.json prompts: 0=straight, 2=wave, 21="齐下巴，不要大波浪，只要直发"
    q_three = expand_controls(torch.stack([q_factors[0], q_factors[2], q_factors[21]]))
    q_fields = decode_fields(g2(x_tensor.expand(3, -1, -1, -1), q_three))
    q_fields_np = q_fields.cpu().numpy()
    q_inpainted: dict[str, Image.Image] = {}
    for idx_k, key_name in enumerate(("straight", "wave", "negated")):
        orig_q, _, _ = draw_brush_pair(base_rgb, q_fields[idx_k], side_mask, brush)
        gen_arr, _ = inpaint_unfiltered(inpaint_pipe, orig_q, side_mask, SIDEHAIR_PROMPT)
        q_inpainted[key_name] = Image.fromarray(composite_inpaint(base_rgb, gen_arr, side_mask, pencil_canvas.lock))

    manifest_records.append(
        grid(
            assets / "fig-14-negation-readout.webp",
            ["直发参照", "否定句预测场", "否定句成图", "波浪参照"],
            [
                [bge_inpainted["straight"], field_view(bge_fields_np[3], base_pil), bge_inpainted["negated"], bge_inpainted["wave"]],
                [q_inpainted["straight"], field_view(q_fields_np[2], base_pil), q_inpainted["negated"], q_inpainted["wave"]],
            ],
            row_labels=["BGE", "Qwen"],
        )
    )

    # 图 13：几何曲线干预（直发、轻微波浪、全段波浪、耳下起弯）+ 图 20：侧发罩染内缘收色
    proposal = propose_sidehair(pencil_canvas, prepared.labels)
    late_geom = resolve_hair(parse_hair("两侧头发留到下巴，耳下开始明显波浪"), proposal.anchors, prepared.labels)
    assert late_geom.onset_y is not None

    onset_crops = []
    wave_side_rgb = None
    for key_g, text_g in (
        ("straight", "两侧头发留到下巴，直发"),
        ("soft", "两侧头发留到下巴，轻微波浪"),
        ("wave", "两侧头发留到下巴，明显波浪"),
        ("late", "两侧头发留到下巴，耳下开始明显波浪"),
    ):
        geom = resolve_hair(parse_hair(text_g), proposal.anchors, prepared.labels)
        guide_rgb = draw_guide(base_rgb, proposal, geom)
        gen_arr, _ = inpaint_unfiltered(inpaint_pipe, guide_rgb, proposal.mask, SIDEHAIR_PROMPT)
        res_rgb = composite_inpaint(base_rgb, gen_arr, proposal.mask, proposal.lock)
        if key_g == "wave":
            wave_side_rgb = res_rgb
        pair_im = [Image.fromarray(arr).crop((0, 45, 150, 445)).resize((225, 600)) for arr in (guide_rgb, res_rgb)]
        for crop_im in pair_im:
            line_d = ImageDraw.Draw(crop_im)
            for y_ref, col_ref in ((late_geom.onset_y, COLORS[1]), (late_geom.tip_y, COLORS[0])):
                y_px = round((y_ref - 45) * 1.5)
                line_d.line((0, y_px, 23, y_px), col_ref, 5)
                line_d.line((201, y_px, 224, y_px), col_ref, 5)
        onset_crops.append(pair_im)

    manifest_records.append(
        grid(
            assets / "fig-13-wave-onset.webp",
            ["直发", "轻微波浪", "全段波浪", "耳下起弯"],
            [list(r) for r in zip(*onset_crops, strict=True)],
            row_labels=["草稿", "成图"],
        )
    )

    assert wave_side_rgb is not None
    wave_pil = Image.fromarray(wave_side_rgb)
    manifest_records.append(
        draw_glaze_taper(
            assets / "fig-20-glaze-taper.webp", pencil_canvas, proposal, wave_pil,
            parse_face(painter.parser, wave_pil),
        )
    )

    total_bytes = sum(r["bytes"] for r in manifest_records)
    summary = {
        "source_portrait": "Commander Eileen M. Collins (Robert Markowitz / NASA, S99-00858 / GPN-2000-001177)",
        "source_portrait_sha256": NASA_SHA256,
        "cuhk_images_read": 0,
        "asset_count": len(manifest_records),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 3),
        "teaser_late_strokes": stroke_count_late,
        "landmarks": {
            "eye_span_px": round(head_lm.eye_span, 2),
            "ear_onset_y": round(late_geom.onset_y, 2),
            "chin_y": round(late_geom.tip_y, 2),
        },
        "assets": manifest_records,
    }
    (ROOT / "local/figures_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"全部 {len(manifest_records)} 件公开资源已生成！总计 {summary['total_mib']} MiB (< 32 MiB)。", flush=True)


if __name__ == "__main__":
    main()
