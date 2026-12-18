"""从训练日志与已复核的验证图导出离线研究页，不含照片、模型或凭据。"""

import argparse
from base64 import b64encode
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from portrait_studio.assets import SPLIT_HASH


COLORS = ("#18756c", "#c16734", "#5655ab", "#9d4862")
MODES = ("base", "double", "edit", "response")
NAMES = ("基础", "重建加倍", "编辑成图", "直接差值")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def curves(pilot: Path, train: dict, scores: dict, font: str) -> Image.Image:
    chart = Image.new("RGB", (1480, 1024), "#faf9f5")
    draw = ImageDraw.Draw(chart)
    small, body, title, heading = [ImageFont.truetype(font, n) for n in (18, 21, 26, 34)]
    draw.text((42, 25), "训练与验证   /   三类结构稿、扩散适配器、笔画预测", font=heading, fill="#173b39")

    def panel(i: int, name: str, unit: str, series: dict[str, list[float]], step: int = 1) -> None:
        x, y = 36+724*(i % 2), 94+310*(i//2)
        draw.text((x, y), name, font=title, fill="#173b39")
        flat = np.concatenate(list(series.values()))
        lo, hi = float(flat.min()), float(flat.max())
        last = max(map(len, series.values()))
        if not np.isfinite(flat).all() or last < 2 or hi <= lo:
            raise ValueError("曲线数据不完整")
        for j in range(4):
            v = hi-(hi-lo)*j/3
            draw.line((x+85, y+65+52*j, x+662, y+65+52*j), fill="#dadfdc")
            draw.text((x+76, y+65+52*j), f"{v:.4f}", font=small, anchor="rm", fill="#556761")
        for j, (label, values) in enumerate(series.items()):
            pts = [(x+85+577*t/(last-1), y+65+156*(hi-v)/(hi-lo)) for t, v in enumerate(values)]
            draw.line(pts, fill=COLORS[j], width=3, joint="curve")
            draw.text((x+85+j*145, y+261), "● "+label, font=body, fill=COLORS[j])
        draw.text((x+85, y+226), str(step), font=small, fill="#556761")
        draw.text((x+662, y+226), f"{last*step} {unit}", font=small, anchor="ra", fill="#556761")

    history = {}
    for key, folder in (("CNN", "cnn"), ("U-Net", "unet-gn"), ("cGAN", "gan-gn"), ("LoRA", "lora")):
        meta = read(pilot/folder/"run.json")
        with (pilot/folder/"history.csv").open(encoding="utf-8-sig") as stream:
            logs = list(csv.DictReader(stream))
        if meta["split_sha256"] != SPLIT_HASH or len(logs) != meta.get("epochs", meta.get("steps")):
            raise ValueError("训练划分或轮次不匹配")
        history[key] = {k: [float(r[k]) for r in logs] for k in logs[0]}
    lora = history.pop("LoRA")
    panel(0, "01   历史验证 · SSIM ↑", "轮", {k: v["val_ssim"] for k, v in history.items()})
    panel(1, "02   历史验证 · 灰度 MAE ↓", "轮", {k: v["val_mae"] for k, v in history.items()})
    panel(2, "03   cGAN · 两项训练损失", "轮", {"D": history["cGAN"]["d"], "G 对抗项": history["cGAN"]["adv"]})
    panel(3, "04   CUHK LoRA · 噪声预测 MSE", "步", {"每 50 步均值": np.mean(
        np.asarray(lora["noise_mse"]).reshape(-1, 50), axis=1).tolist()}, 50)
    runs = train["runs"]
    if (not train.get("response") or train["steps"] != 2000 or train["seeds"] != [42, 1024, 2026]
            or train["val_sha256"] != scores["val_sha256"] or scores["scenes"] != 256
            or [(s, m) for s in train["seeds"] for m in MODES] != [(r["seed"], r["mode"]) for r in runs]
            or [r["sha256"] for r in runs] != [r["sha256"] for r in scores["runs"]]):
        raise ValueError("需要本轮完整的四组配对训练与对应评价")
    for i, field, label in [(4, "soft_mae", "05   StrokeNet · 原宽验证 MAE ↓"),
                            (5, "soft_thin_mae", "06   StrokeNet · 缩细 35% 验证 MAE ↓")]:
        series = {}
        for mode, name in zip(MODES, NAMES, strict=True):
            samples = [[point[field] for point in r["curve"]] for r in runs if r["mode"] == mode]
            series[name] = np.mean(samples, axis=0).tolist()
        panel(i, label, "步", series, 200)
    return chart


def preview(path: Path, digest: str | None = None) -> str:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    if digest and sha256(rgb.tobytes()).hexdigest() != digest:
        raise ValueError("展示图与实验记录不符")
    buffer = BytesIO()
    rgb.thumbnail((236, 295), Image.Resampling.LANCZOS)
    rgb.save(buffer, "JPEG", optimize=True, quality=75)
    return "data:image/jpeg;base64,"+b64encode(buffer.getvalue()).decode("ascii")


def path_board(root: Path, font: str) -> Image.Image:
    """直接取 evaluate_paths 的第一个对照板，略去距离组，保留平行、交叉和浅墨难例。"""
    with Image.open(root/"comparison-42.png") as image:
        if image.size != (1380, 1578):
            raise ValueError("需要完整的七列、八行笔画对照")
        result = Image.new("RGB", (1052, 581), "#f6f5f0")
        draw = ImageDraw.Draw(result)
        labels = ["输入原宽", "缩细真值", "独立短线", "统一材质", "变宽变墨", "保留叠墨"]
        for i, (col, text) in enumerate(zip((0, 1, 2, 4, 5, 6), labels, strict=True)):
            x = 10+174*i
            draw.text((x, 21), text, font=ImageFont.truetype(font, 18), fill="#235347", anchor="lm")
            for row in (1, 2, 3):
                left, top = col*198, row*198
                tile = image.crop((left, top, left+192, top+192))
                result.paste(tile.resize((163, 163), Image.Resampling.NEAREST), (x, 46+(row-1)*177))
    return result


def export(pilot: Path, portraits: Path, root: Path, out: Path, font: str) -> None:
    scores = read(root/"s1-delta-eval/metrics.json")
    chart = curves(pilot, read(root/"s1-delta/run.json"), scores, font)
    out.mkdir(parents=True, exist_ok=False)
    chart.save(out/"training.png")
    frames = []
    other = {}
    for group in ("other", "previous"):
        record = read(root/f"side-final-{group}"/"checks.json")
        if group == "other":
            other = record["summary"]
        for r in record["rows"]:
            f = r["frame"]
            if not f.isascii() or not f.replace("-", "").isalnum():
                raise ValueError("不合法的人物编号")
            p = root/f"side-v2-{group}"/f
            base = preview(portraits/f/"pencil/base.png", r["base_sha256"])
            item: dict = dict(frame=f, base=base, group=group, trials=[], reason=r.get("rejected"))
            if r["trials"]:
                item["guides"] = [preview(p/(k+".png")) for k in ("mask", "straight", "wave")]
            for t in r["trials"]:
                seed = t["seed"]
                if type(seed) is not int:
                    raise ValueError("种子无效")
                images = []
                for m in ("plain", "straight", "wave"):
                    info = t["methods"][m]
                    images.append(None if info["filtered"] else preview(p/f"{m}-{seed}.png", info["sha256"]))
                item["trials"].append(dict(seed=seed, images=images, response=t.get("wave", {}).get("response")))
            frames.append(item)
    frames.sort(key=lambda r: not r["trials"])
    paths = read(root/"profile-final/metrics.json")
    if paths["seed"] != 4104 or paths["per_family"] != 24 or [r["checkpoint_sha256"] for r in paths["runs"]] != [
            r["sha256"] for r in scores["runs"] if r["mode"] == "edit"]:
        raise ValueError("路径对照与本轮编辑组不匹配")
    path_board(root/"profile-final", font).save(out/"paths.png")
    summary: dict = {"frames": frames, "other": other, "strokes": [], "paths": []}
    for mode, name in zip(MODES, NAMES, strict=True):
        group_scores = [r["hard"] for r in scores["runs"] if r["mode"] == mode]
        summary["strokes"].append([name, *np.mean([[r["mae"][0], r["unseen_mae"], r["unseen_response"]]
                                                   for r in group_scores], axis=0).tolist()])
    for mode, name in (("independent", "独立短线"), ("tangent", "统一材质"), ("profile", "变宽变墨"),
                       ("overlap", "保留叠墨")):
        samples = [r[mode] for run in paths["runs"] for r in run["rows"]]
        summary["paths"].append([name, *np.mean([[s["recon"], s["response"], 100*s["gap"]]
                                                for s in samples], axis=0).tolist()])
    template = Path(__file__).with_name("study.html").read_text(encoding="utf-8")
    html = template.replace("__CURVES__", b64encode((out/"training.png").read_bytes()).decode("ascii"))
    html = html.replace("__PATHS__", b64encode((out/"paths.png").read_bytes()).decode("ascii"))
    html = html.replace("__STUDY__", json.dumps(summary, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c"))
    (out/"index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pilot", type=Path, help="05 的 outputs/pilot")
    cli.add_argument("portraits", type=Path, help="06 的 outputs/compose-val")
    cli.add_argument("experiments", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--font", default="msyh.ttc", help="能显示中文的字体文件")
    args = cli.parse_args()
    export(args.pilot, args.portraits, args.experiments, args.out, args.font)
