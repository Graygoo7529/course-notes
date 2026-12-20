"""S5 眼周结构实验：同画法、同噪声比较两档精修与空间融合，保留被过滤项。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from portrait_studio import media
from portrait_studio.commands import compile_request
from portrait_studio.paint import Painter
from portrait_studio.parsing import parse
from portrait_studio.refinement import EYE_STRENGTH, eye_band, fuse_eyes
from portrait_studio.validation import portrait, validation_pairs


LOOK = "柔和素描，明暗柔和，炭粉颗粒"
SEEDS = (42, 1024, 2026, 3407)


def measure(image: Image.Image, artist: Image.Image, band: Image.Image, labels: np.ndarray) -> dict:
    region = np.asarray(band) == 255
    gray = image.convert("L")
    pixels = np.asarray(gray, float)
    edges = np.abs(pixels-np.asarray(gray.filter(ImageFilter.GaussianBlur(2))))
    return {"sha256": sha256(image.tobytes()).hexdigest(), "glasses": int(((labels == 3) & region).sum()),
            "detail": float(edges[region].mean()),
            "mae": float(np.abs(pixels-np.asarray(artist.convert("L")))[region].mean())}


def run(out: Path, baseline: Path, parser: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    painter = Painter(baseline, parser)
    pipe = media.load_pipeline(baseline)
    request = compile_request(LOOK, 0)
    rows = []
    for i, pair in enumerate(validation_pairs(baseline)):
        frame = painter.prepare(pair)
        band = eye_band(frame.labels)
        narrow = eye_band(frame.labels, narrow=True)
        artist = portrait(pair.sketch)
        recipe, initial = frame.compose(request)
        folder = out/pair.subject
        folder.mkdir()
        initial.save(folder/"initial.png")
        band.save(folder/"band.png")
        for seed in SEEDS if i < 6 else SEEDS[:1]:
            options = {"normal": (initial, media.STRENGTH, media.WEIGHT),
                       "gentle": (initial, EYE_STRENGTH, media.WEIGHT)}
            if i < 6 and seed == media.SEED:
                plain = frame.compose(compile_request("柔和素描，明暗柔和", 0))[1]
                options.update(plain=(plain, media.STRENGTH, media.WEIGHT),
                               light_lora=(initial, media.STRENGTH, 0.50),
                               low=(initial, 0.35, media.WEIGHT))
            images = {key: media.generate(pipe, start, recipe, direction=request.direction, seed=seed,
                                          strength=strength, weight=weight)
                      for key, (start, strength, weight) in options.items()}
            normal, gentle = images["normal"], images["gentle"]
            images.update(narrow=None, wide=None, fused=None)
            if normal is not None and gentle is not None:
                images["narrow"] = fuse_eyes(normal, gentle, narrow, sharpen=False)
                images["wide"] = fuse_eyes(normal, gentle, band, sharpen=False)
                fused = fuse_eyes(normal, gentle, band)
                fixed = np.asarray(band) == 0
                np.testing.assert_array_equal(np.asarray(fused)[fixed], np.asarray(normal)[fixed])
                images["fused"] = fused
            stats = {}
            for key, image in images.items():
                if image is None:
                    stats[key] = None
                else:
                    image.save(folder/f"{seed}-{key}.png")
                    stats[key] = measure(image, artist, narrow, parse(painter.parser, image))
            rows.append({"subject": pair.subject, "seed": seed, "results": stats})
        (out/"report.json").write_text(json.dumps({"command": LOOK, "rows": rows}, indent=2,
                                                  ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(pair.subject, len(rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "baseline", "parser"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
