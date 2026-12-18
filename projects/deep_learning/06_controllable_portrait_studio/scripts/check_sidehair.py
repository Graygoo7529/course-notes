"""重算自动草稿与允许区，核验每张输出，并在独立副本上验证侧发能否继续落笔。"""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from portrait_studio.assets import read_mask
from portrait_studio.hairstyle import propose
from portrait_studio.studio import Studio
if __package__:
    from .check_shapes import rebuild
    from .evaluate_sidehair import GUIDES, METHODS, SEEDS, wave_response
else:
    from check_shapes import rebuild
    from evaluate_sidehair import GUIDES, METHODS, SEEDS, wave_response


def summarize(rows: list[dict]) -> dict:
    """先在每个人内部配对种子，再对人物等权平均。"""
    samples = []
    counts = {"people": len(rows), "attempts": 0, "generated": 0, "complete": 0, "paired": 0,
              "rebuilt": 0, "lower_edit": 0}
    for row in rows:
        paired = []
        for trial in row["trials"]:
            values = trial["methods"]
            counts["attempts"] += len(values)
            counts["generated"] += sum(not v["filtered"] for v in values.values())
            counts["rebuilt"] += sum("changed" in v.get("edit", {}) for v in values.values())
            counts["lower_edit"] += sum(v.get("edit", {}).get("changed_below_300", 0) > 0
                                        for v in values.values())
            if not all(not v["filtered"] and "dark_pct" in v for v in values.values()):
                continue
            counts["complete"] += 1
            if "response" not in trial.get("wave", {}):
                continue
            counts["paired"] += 1
            paired.append({**trial["wave"], **{m: values[m]["dark_pct"] for m in METHODS}})
        if paired:
            samples.append({k: float(np.mean([x[k] for x in paired])) for k in paired[0]})
    report: dict = {**counts, "paired_people": len(samples)}
    if samples:
        report.update({k: float(np.mean([x[k] for x in samples])) for k in samples[0]})
    return report


def check(root: Path, run: Path, out: Path, baseline: Path, weight: Path) -> None:
    from portrait_studio.parsing import load_parser, parse
    from portrait_studio.validation import portrait, validation_pairs

    data = json.loads((run/"run.json").read_text(encoding="utf-8"))
    if data["drafts"] or data["group"] not in ("previous", "other"):
        raise ValueError("需要完整的侧发推理记录")
    pairs = [p for p in validation_pairs(baseline) if (p.subject in GUIDES) == (data["group"] == "previous")]
    parser = load_parser(weight, "cuda")
    out.mkdir(parents=True, exist_ok=False)
    for pair, row in zip(pairs, data["rows"], strict=True):
        frame = pair.subject
        c = Studio(root/frame/"pencil").canvas
        if (frame != row["frame"] or c.source["split"] != "val" or c.source["photo_sha256"] != pair.photo_sha256
                or sha256(c.base.tobytes()).hexdigest() != row["base_sha256"]):
            raise ValueError("验证输入与记录不符")
        try:
            p = propose(c, parse(parser, portrait(pair.photo)))
        except ValueError as exc:
            if row.get("rejected") != str(exc) or row["trials"]:
                raise
            continue
        folder = run/frame
        if asdict(p.anchors) != row["anchors"] or [t["seed"] for t in row["trials"]] != list(SEEDS):
            raise ValueError("几何或种子不一致")
        for key in ("mask", "lock"):
            np.testing.assert_array_equal(read_mask(folder/f"{key}.png"), getattr(p, key))
        for key in ("straight", "wave"):
            np.testing.assert_array_equal(np.array(Image.open(folder/f"{key}.png")), getattr(p, key))
        for trial in row["trials"]:
            seed = trial["seed"]
            images = {}
            if set(trial["methods"]) != set(METHODS):
                raise ValueError("缺少完整的三路对照")
            for method in METHODS:
                result = trial["methods"][method]
                path = folder/f"{method}-{seed}.png"
                if result["filtered"]:
                    if path.exists():
                        raise ValueError("过滤项不应有成图")
                    continue
                image = Image.open(path).convert("RGB")
                rgb = np.array(image)
                if sha256(rgb.tobytes()).hexdigest() != result["sha256"]:
                    raise ValueError("成图校验失败")
                np.testing.assert_array_equal(rgb[~p.mask | p.lock], c.base[~p.mask | p.lock])
                images[method] = rgb
                if method == "plain":
                    continue
                source = dict(frame_id=frame, method=method, seed=seed, parent_rgb_sha256=row["base_sha256"],
                              sidehair=asdict(p.anchors))
                target = out/frame/f"{method}-{seed}"
                # 保留几何提案所用的全部保护区，不允许重建笔层后重新开放面部或衣领。
                result["edit"] = rebuild(target, replace(c, lock=p.lock), image, p.mask, parse(parser, image),
                                         getattr(p, method), source)
            if "wave" in images and "straight" in images:
                actual = wave_response(images["straight"], images["wave"], p)
                if actual.keys() != trial["wave"].keys():
                    raise ValueError("弯曲响应字段不一致")
                for key, value in actual.items():
                    np.testing.assert_allclose(value, trial["wave"][key], rtol=1e-8, atol=1e-8)
    data["summary"] = summarize(data["rows"])
    (out/"checks.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(data["summary"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--parser", type=Path, required=True)
    args = cli.parse_args()
    check(args.root, args.run, args.out, args.baseline, args.parser)
