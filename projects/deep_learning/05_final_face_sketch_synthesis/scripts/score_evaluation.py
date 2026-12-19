"""从 evaluate.py 的无损结果离线统一计分。不运行生成器；默认只接受验证集。"""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from face_sketch.config import load_experiment_config
from face_sketch.data import SubjectPair
from face_sketch.data.cuhk import content_box, processed
from face_sketch.diffusion import REVISION, WEIGHTS
from face_sketch.evaluation.cohort import (
    PAIRED, ROUTES, STOCHASTIC, diversity, paired_effects, spread_summary, style, style_gap, summarize,
)
from face_sketch.evaluation.perceptual import ASSETS, CALIBRATION, Perceptual
from face_sketch.experiment import content_scores, load_split
if __package__:
    from .evaluate import data_digest, digest, sample_name, trials
else:
    from evaluate import data_digest, digest, sample_name, trials


def validate(run: dict, ids: list[str], seeds: list[int]) -> dict:
    if (not run["lora"] or run["n"] != len(ids) or len(set(ids)) != len(ids)
            or run["seeds"] != seeds):
        raise ValueError("需要同一名单、种子的完整六路结果")
    schedule = trials(run["seed"], tuple(seeds), run["photo_strength"], run["fusion_strength"],
                      run["equal_strength_control"])
    expected: dict[tuple[str, int | None], float | None] = {(name, None): None for name in PAIRED}
    expected.update({(name, seed): strength for name, seed, strength in schedule})
    index = {}
    for row in run["attempts"]:
        key = row["id"], row["route"], row["seed"]
        if (key in index or key[0] not in ids or key[1:] not in expected or expected[key[1:]] != row["strength"]
                or type(row["filtered"]) is not bool or row["filtered"] != (row["sha256"] is None)
                or (row["filtered"] and row["route"] in PAIRED)
                or not np.isfinite(row["seconds"]) or row["seconds"] < 0):
            raise ValueError(f"重复、无效或错配的推理记录：{key}")
        index[key] = row
    if len(index) != len(expected)*len(ids):
        raise ValueError("缺少推理记录，不能推断为过滤")
    return index


def load_gray(path: Path, size: tuple[int, int], row: dict) -> np.ndarray | None:
    if row["filtered"]:
        if path.exists():
            raise ValueError("已过滤的样本不得有占位输出")
        return None
    with Image.open(path) as im:
        if im.format != "PNG" or im.mode != "L" or im.size != size:
            raise ValueError(f"输出尺寸或格式错误：{path}")
        pixels = np.array(im)
    if sha256(pixels.tobytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"输出像素与生成记录不符：{path}")
    return pixels


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(source: Path, out: Path, split: str, device: str) -> None:
    config = Path("configs/default.toml")
    cfg = load_experiment_config(config)
    manifest, sha = load_split(cfg)
    summary = source/"summary.json"
    run = json.loads(summary.read_bytes())
    if (run["split"] != split or run["split_sha256"] != sha
            or run["config_sha256"] != sha256(config.read_text(encoding="utf-8").encode()).hexdigest()):
        raise ValueError("评测划分或配置不符")
    if (run.get("revision") != REVISION or run["weights"].get("sd") != WEIGHTS
            or run["steps"] != cfg.diffusion.num_inference_steps or run["guidance"] != cfg.diffusion.guidance_scale
            or run["prompt"] != cfg.diffusion.prompt_template or run["scheduler"] != "DPMSolverMultistepScheduler"):
        raise ValueError("需要匹配配置的 SD 1.5 六路结果")
    pairs = manifest.val if split == "val" else manifest.test
    ids = [p.subject_id for p in pairs]
    seeds = list(cfg.diffusion.diversity_seeds) if run["multiseed"] else [run["seed"]]
    index = validate(run, ids, seeds)
    root = cfg.paths.processed_data_dir
    if data_digest(root, pairs) != run["data_sha256"]:
        raise ValueError("输入图或画师稿与生成记录不符")
    if out.exists():
        raise FileExistsError("请使用新计分目录")
    box = content_box(cfg.data.image_size)

    def artist(person: SubjectPair) -> np.ndarray:
        with Image.open(processed(root, person.sketch_relpath)) as im:
            return np.array(im.convert("L").crop(box))

    train = np.stack([style(artist(p)) for p in manifest.train])
    reference = train.mean(0)
    model = Perceptual(cfg.paths.checkpoints_dir/"metrics", device)
    routes = ROUTES + (("fusion_equal",) if run["equal_strength_control"] else ())
    rows, spread, features = [], [], {}
    for pair in pairs:
        person = pair.subject_id
        folder = source/person
        target = artist(pair)
        with Image.open(folder/"artist.png") as saved:
            np.testing.assert_array_equal(np.array(saved), target)
        target_t = torch.from_numpy(target)[None, None].float()/255
        images, keys = [], []
        for route in routes:
            if route in PAIRED:
                use = [None]
            else:
                use = seeds if route in STOCHASTIC else [run["seed"]]
            for seed in use:
                key = person, route, seed
                path = folder/(sample_name(route, seed, run["seed"])+".png")
                gray = load_gray(path, (target.shape[1], target.shape[0]), index[key])
                if gray is not None:
                    images.append(gray)
                    keys.append(key)
        batch = torch.from_numpy(np.stack(images))[:, None].float()/255
        descriptions = [style(img) for img in images]
        distances = model.distance(batch, target_t.expand_as(batch))
        primary = [i for i, key in enumerate(keys) if key[2] in (None, run["seed"])]
        pool = model.features(torch.cat((target_t, batch[primary])))
        features[person, "artist"] = pool[0]
        for i, feature in zip(primary, pool[1:], strict=True):
            features[person, keys[i][1]] = feature
        for i, key in enumerate(keys):
            values = content_scores(batch[i:i+1], target_t)
            identical = bool(torch.equal(batch[i:i+1], target_t))
            if identical:
                values.pop("psnr")  # 完全相同的图不以有限的 dB 上限计入均值。
            desc = descriptions[i]
            row = dict(**index[key], **values, identical=identical, lpips=float(distances[i]),
                       white=float(desc[0]), dark=float(desc[1]), style_gap=style_gap(desc, reference))
            index[key] = row
            if i in primary:
                rows.append(row)
        for name in STOCHASTIC:
            ii = [i for i, key in enumerate(keys) if key[1] == name]
            stats = diversity(batch[ii], [descriptions[i] for i in ii], model) if len(ii) >= 2 else {}
            spread.append(dict(id=person, route=name, seeds=[keys[i][2] for i in ii], **stats))

    # 附加对照缺失时不能连带删掉六路主表的人物。
    groups = summarize(ids, ROUTES, rows, features)
    if run["equal_strength_control"]:
        groups["with_control"] = summarize(ids, routes, rows, features)
    comparison_ids = groups.get("with_control", groups)["common_ids"]
    timing = {}
    for name in routes:
        attempts = [r for r in index.values() if r["route"] == name]
        ms = [1000*r["seconds"] for r in attempts]
        timing[name] = dict(n=len(ms), filtered=sum(r["filtered"] for r in attempts), mean_ms=float(np.mean(ms)),
                            p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)))
    effects = paired_effects(rows, comparison_ids, control=run["equal_strength_control"])
    report = dict(split=split, n=len(ids), seed=run["seed"], seeds=seeds, split_sha256=sha,
                  effects_ids=comparison_ids, effects=effects,
                  source_sha256=digest(summary), weights=run["weights"], train_sha256=data_digest(root, manifest.train),
                  versions={k: version(k) for k in ("torch", "torchvision", "lpips", "pytorch-fid", "numpy", "pillow")},
                  metrics_device=device, metrics_assets=ASSETS, calibration=CALIBRATION,
                  train_style=reference.tolist(), timing=timing, **groups)
    if len(seeds) > 1:
        report["diversity"] = spread_summary(spread, ids, seeds)
    out.mkdir(parents=True)
    columns = ("id", "route", "seed", "strength", "filtered", "seconds", "sha256", "identical",
               "mae", "psnr", "ssim", "lpips", "white", "dark", "style_gap")
    save_csv(out/"cases.csv", [{k: r.get(k) for k in columns} for r in index.values()])
    if len(seeds) > 1:
        cols = ("id", "route", "seeds", "mae", "lpips", "style_spread")
        save_csv(out/"diversity.csv", [{k: r.get(k) for k in cols} for r in spread])
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), "utf-8")
    print(json.dumps(groups["common"], indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--split", choices=("val", "test"), default="val")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    torch.set_num_threads(4)
    score(**vars(cli.parse_args()))
