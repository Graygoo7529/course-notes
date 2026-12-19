"""把统一验证主表、逐人图像、跨种子和矢量对照打成离线页。默认不嵌入源照片。"""

import argparse
from base64 import b64encode
import csv
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from face_sketch.config import load_experiment_config
from face_sketch.data.cuhk import content_box, processed
from face_sketch.experiment import load_split
from face_sketch.postprocess import sketch_to_svg
if __package__:
    from .evaluate import digest, sample_name
    from .score_evaluation import load_gray, validate
else:
    from evaluate import digest, sample_name
    from score_evaluation import load_gray, validate


def encoded(data: bytes, mime: str) -> str:
    return f"data:image/{mime};base64," + b64encode(data).decode("ascii")


def thumbnail(image: Image.Image) -> str:
    buf = BytesIO()
    image.save(buf, "WEBP", quality=81)
    return encoded(buf.getvalue(), "webp")


def export(source: Path, metrics: Path, out: Path, photos: bool) -> None:
    cfg = load_experiment_config(Path("configs/default.toml"))
    manifest, sha = load_split(cfg)
    scores = json.loads((metrics/"summary.json").read_bytes())
    run = json.loads((source/"summary.json").read_bytes())
    if (scores["source_sha256"] != digest(source/"summary.json") or scores["split_sha256"] != sha
            or scores["split"] != "val" or run["split"] != "val" or "diversity" not in scores
            or "with_control" not in scores):
        raise ValueError("请提供相互匹配的多种子、等强度验证结果")
    ids = [p.subject_id for p in manifest.val]
    index = validate(run, ids, list(cfg.diffusion.diversity_seeds))
    with (metrics/"cases.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(index):
        raise ValueError("逐人记录数量不符")
    box = content_box(cfg.data.image_size)
    size = (box[2]-box[0], box[3]-box[1])
    people: dict = {}
    for pair in manifest.val:
        person = pair.subject_id
        folder = source/person
        with Image.open(processed(cfg.paths.processed_data_dir, pair.sketch_relpath)) as im:
            artist = thumbnail(im.convert("L").crop(box))
        images = {"artist": artist}
        if photos:
            with Image.open(folder/"photo.png") as im:
                images["photo"] = thumbnail(im)
        # 不把任意本地 SVG 内容直接嵌入 HTML；从已核对的 cGAN 灰稿重建并与归档对照。
        people[person] = {"images": images, "values": {}}
    for row in rows:
        name, person = row["route"], row["id"]
        seed = int(row["seed"]) if row["seed"] else None
        attempt = index.pop((person, name, seed))
        if row["sha256"] != (attempt["sha256"] or "") or row["filtered"] != str(attempt["filtered"]):
            raise ValueError("计分表与生成记录不一致")
        stem = sample_name(name, seed, run["seed"])
        folder = source/person
        pixels = load_gray(folder/f"{stem}.png", size, attempt)
        if pixels is None:
            continue
        images = people[person]["images"]
        images[stem] = thumbnail(Image.fromarray(pixels))
        people[person]["values"][stem] = [float(row[k]) for k in ("ssim", "lpips")]
        if name == "gan":
            v = sketch_to_svg(pixels, cfg.vectorize)
            if (folder/"gan.svg").read_text("utf-8") != v.svg_text:
                raise ValueError("矢量归档与生成稿不符")
            with Image.open(folder/"gan_binary.png") as im:
                np.testing.assert_array_equal(v.binary_lineart, np.array(im))
            images["binary"] = encoded((folder/"gan_binary.png").read_bytes(), "png")
            images["svg"] = encoded(v.svg_text.encode(), "svg+xml")
    payload = dict(people=people, main=scores["with_control"]["common"], seeds=scores["seeds"],
                   primary=scores["seed"], timing=scores["timing"], diversity=scores["diversity"],
                   photo=run["photo_strength"], fusion=run["fusion_strength"])
    page = Path(__file__).with_name("evaluation.html").read_text("utf-8")
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    with out.open("x", encoding="utf-8") as f:
        f.write(page.replace("__DATA__", data))
    print(len(ids), "subjects,", out.stat().st_size, "bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("metrics", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--photos", action="store_true", help="另嵌入源照片，仅限获准的本机课程演示")
    export(**vars(cli.parse_args()))
