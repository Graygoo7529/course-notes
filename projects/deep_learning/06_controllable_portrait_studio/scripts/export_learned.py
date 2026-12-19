"""核对两条中文前端的实际预览、缩细与重绘存档，导出失败例也可切换的离线图册。"""

import argparse
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from portrait_studio.assets import read_mask
from portrait_studio.studio import Studio
if __package__:
    from .paint_structure import CASES
else:
    from paint_structure import CASES


def thumbnail(rgb: np.ndarray) -> str:
    buffer = BytesIO()
    Image.fromarray(rgb).resize((180, 225), Image.Resampling.LANCZOS).save(buffer, "WEBP", quality=65)
    return "data:image/webp;base64,"+b64encode(buffer.getvalue()).decode("ascii")


def check(folder: Path, records: dict, base: np.ndarray, mask: np.ndarray) -> tuple[dict, dict]:
    if set(records) != set(CASES):
        raise ValueError("实验分组不完整")
    tiles, results = {}, {}
    for key, item in records.items():
        draft, thin = (np.array(Image.open(folder/f"{key}-{v}.png")) for v in ("draft", "thin"))
        for rgb in (draft, thin):
            np.testing.assert_array_equal(rgb[~mask], base[~mask])
        pixels = int(np.any(draft != thin, axis=-1).sum())
        if (thin < draft).any() or not pixels or pixels != item["thinned_pixels"]:
            raise ValueError("草稿缩细不符")
        path = folder/f"{key}-result.png"
        result = None
        if item["filtered"]:
            if path.exists():
                raise ValueError("过滤项不应有成图")
        else:
            rgb = np.array(Image.open(path))
            np.testing.assert_array_equal(rgb[~mask], base[~mask])
            if sha256(rgb.tobytes()).hexdigest() != item["sha256"]:
                raise ValueError("成图内容与记录不符")
            result = thumbnail(rgb)
            results[key] = rgb[mask].astype(float)
        tiles[key] = [thumbnail(draft), result]
    delta = {}
    for key in ("negated", "metaphor", "late"):
        if {key, "straight", "wave"} <= results.keys():
            delta[key] = {ref: float(np.abs(results[key]-results[ref]).mean()) for ref in ("straight", "wave")}
    return tiles, delta


def export(works: Path, bge: Path, qwen: Path, out: Path) -> None:
    runs = [json.loads((r/"run.json").read_bytes()) for r in (bge, qwen)]
    for run, name in zip(runs, ("bge", "qwen-contrast"), strict=True):
        if (run["encoder"] != name or run["prompts"] != CASES or not run["factorized"]
                or run["mode"] != "G2" or run["seed"] != 42 or run["diffusion_seed"] != 42):
            raise ValueError("需要同一结构模型和扩散设置下的两组结果")
    people: dict = {}
    checks = {}
    for a, b in zip(runs[0]["rows"], runs[1]["rows"], strict=True):
        f = a["frame"]
        if f != b["frame"] or f in people or not f.isascii() or not f.replace("-", "").isalnum():
            raise ValueError("人物顺序或编号不符")
        c = Studio(works/f/"pencil").canvas
        if c.source["split"] != "val" or c.source["frame_id"] != f:
            raise ValueError("仅限验证人物")
        people[f] = {"base": thumbnail(c.base)}
        if a.get("rejected") != b.get("rejected"):
            raise ValueError("两组人物筛选不同")
        if "rejected" in a:
            people[f]["reason"] = a["rejected"]
            continue
        mask = read_mask(bge/f/"mask.png")
        np.testing.assert_array_equal(mask, read_mask(qwen/f/"mask.png"))
        if (mask & c.lock).any() or not mask.any():
            raise ValueError("允许区与锁区冲突")
        checks[f] = {}
        for root, row, key in ((bge, a, "bge"), (qwen, b, "qwen")):
            people[f][key], checks[f][key] = check(root/f, row["cases"], c.base, mask)
    if len(people) != 19:
        raise ValueError("需要完整 19 人记录")
    template = Path(__file__).with_name("learned.html").read_text("utf-8")
    payload = json.dumps({"people": people, "texts": CASES}, ensure_ascii=False).replace("<", "\\u003c")
    out.mkdir(parents=True, exist_ok=False)
    (out/"index.html").write_text(template.replace("__DATA__", payload), "utf-8")
    (out/"checks.json").write_text(json.dumps(checks, indent=2, allow_nan=False), "utf-8")
    for key in ("bge", "qwen"):
        for name in ("negated", "metaphor", "late"):
            rows = [v[key][name] for v in checks.values() if name in v[key]]
            print(key, name, "closer to straight", sum(t["straight"] < t["wave"] for t in rows), "/", len(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("works", "bge", "qwen", "out"):
        cli.add_argument(key, type=Path)
    export(**vars(cli.parse_args()))
