"""复核第 23 章的漫画对照：起稿淡化与成图局部减纹理共用同一套参照区。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageFilter

from portrait_studio.feedback import emphasis, feedback
from portrait_studio.studio import Studio


def compare(studio: Studio, focus: Studio, out: Path, labels: np.ndarray) -> dict:
    a, b = studio.canvas, focus.canvas
    if (a.background is None or b.background is None or studio.status()["current"] or focus.status()["current"]
            or a.source["direction"] | {"focus": "portrait"} != b.source["direction"]
            or "focus" in a.source["direction"] or a.source["style"] != "comic"):
        raise ValueError("需要同一版漫画底稿与突出人物对照")
    for k in ("frame_id", "seed", "prompt", "negative", "style", "strength", "steps", "weight",
              "guidance", "adapter_sha256", "generator_sha256", "parser_sha256"):
        if a.source[k] != b.source[k]:
            raise ValueError(f"配对条件不一致：{k}")
    paper = a.background & b.background & ~(a.lock | b.lock)
    features = a.lock & b.lock
    if not paper.any() or not features.any():
        raise ValueError("没有共同参照区")
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Studio(copytree(studio.root, Path(tmp)/"work"))
        prompt = "背景安静一点，人物不动，眼睛不要动"
        candidate = work.preview_text(prompt, 0)
        work.confirm(candidate["id"])
        reopened = Studio(work.root)
        quiet = reopened.current_image()
        fixed = ~a.background | a.lock
        np.testing.assert_array_equal(quiet[fixed], a.base[fixed])
        reopened.undo()
        np.testing.assert_array_equal(reopened.current_image(), a.base)
    # 第二套参照完全由原照片决定，涵盖未获准修改的背景，不能用它扩大写回范围。
    outer = np.asarray(Image.fromarray((labels == 0).astype(np.uint8)).filter(ImageFilter.MinFilter(17)), bool)
    face = np.isin(labels, [1, 2, 3, 4, 5, 6, 7, 10, 11, 12])
    if not outer.any() or not face.any():
        raise ValueError("缺少照片参照区")
    result: dict = {"coverage": float((outer & a.background & ~a.lock).sum()/outer.sum()), "wide": {}}
    for key, image in (("poster", a.base), ("focus", b.base), ("quiet", quiet)):
        values = emphasis(image, features, paper)
        if values is None:
            raise ValueError("参照区异常")
        values.update(brightness=float(np.asarray(Image.fromarray(image).convert("L"))[paper].mean()),
                      feature_mae=float(np.abs(image[a.lock].astype(float)-a.base[a.lock]).mean()))
        result[key] = values
        result["wide"][key] = emphasis(image, face, outer)
    result["suggested"] = any(opt["text"] == prompt for opt in feedback(studio, 0)["suggestions"])
    result["checks"] = candidate["checks"]
    Image.fromarray(quiet).save(out)
    return result


def run(root: Path, out: Path, baseline: Path, parser: Path, public: Path | None, device: str) -> dict:
    from portrait_studio.parsing import load_parser, parse
    from portrait_studio.validation import Pair, portrait
    if __package__:
        from .evaluate_direction import inputs
    else:
        from evaluate_direction import inputs

    record = json.loads((root/"report.json").read_bytes())
    if record["source"] != ("public" if public else "val"):
        raise ValueError("样例来源不一致")
    photos = dict(inputs(baseline, public))
    net = load_parser(parser, device)
    pairs = {}
    for row in record["rows"]:
        if row["key"] not in ("poster", "focus"):
            continue
        subject = row["frame"]
        if not subject.replace("-", "").replace("_", "").isalnum():
            raise ValueError("人物编号异常")
        pairs.setdefault(subject, {})[row["key"]] = row
    out.mkdir(parents=True, exist_ok=False)
    results, missing = {}, []
    for subject, pair in pairs.items():
        if pair["poster"]["filtered"] or pair["focus"]["filtered"]:
            missing.append(subject)
            continue
        studios = []
        for key in ("poster", "focus"):
            path = (root/subject/key).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("作品路径越界")
            studio = Studio(path)
            if sha256(studio.canvas.base.tobytes()).hexdigest() != pair[key]["final"]:
                raise ValueError("画稿与历史记录不符")
            studios.append(studio)
        source = photos[subject]
        if isinstance(source, Pair):
            image, frame_id = portrait(source.photo), source.subject
        else:
            image, frame_id = source.image, source.source["frame_id"]
        if studios[0].canvas.source["frame_id"] != frame_id:
            raise ValueError("输入帧与作品不一致")
        results[subject] = compare(*studios, out/f"{subject}.png", parse(net, image))
    if not results:
        raise ValueError("无有效配对")
    summary = {}
    for key in ("poster", "focus", "quiet"):
        summary[key] = {metric: float(np.mean([r[key][metric] for r in results.values()]))
                        for metric in ("brightness", "features", "paper", "gap", "feature_mae")}
        summary[key]["larger_gap"] = sum(r[key]["gap"] > r["poster"]["gap"] for r in results.values())
        summary[key]["wide_gap"] = float(np.mean([r["wide"][key]["gap"] for r in results.values()]))
        summary[key]["wide_positive"] = sum(r["wide"][key]["gap"] > 0 for r in results.values())
    report = {"source": record["source"], "summary": summary, "rows": results, "filtered": missing}
    (out/"report.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), "utf-8")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--parser", type=Path, required=True)
    cli.add_argument("--public", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    print(run(**vars(cli.parse_args()))["summary"])
