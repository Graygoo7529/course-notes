"""在 06 的 media 环境中运行；05 和 06 源码均取自本次交付副本。"""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torchvision.transforms.functional import to_pil_image


@torch.inference_mode()
def render(project: Path, photo: Path, detector: Path, out: Path) -> None:
    baseline = project / "code/05"
    sys.path[:0] = [str(baseline / "src"), str(project / "code/06/src")]
    from portrait_studio.capture import capture
    from portrait_studio.validation import CONTENT
    from face_sketch.config import load_experiment_config
    from face_sketch.evaluation import denormalize_to_unit
    from face_sketch.experiment import load_generator, load_split
    from face_sketch.postprocess import sketch_to_svg

    credits = json.loads((project / "data/public-samples.json").read_bytes())
    expected = next(r["sha256"] for r in credits if r["id"] == "eileen_collins")
    if sha256(photo.read_bytes()).hexdigest() != expected:
        raise ValueError("公开肖像与登记的 NASA 示例不一致")
    cfg = load_experiment_config(baseline / "configs/default.toml")
    paths = replace(cfg.paths, splits_manifest=baseline / cfg.paths.splits_manifest)
    _, split = load_split(replace(cfg, paths=paths))
    model = load_generator(project / "weights/05/outputs/repro-21/gan-gn/best.pt", cfg, split, "gan")
    frame = capture(photo, detector)
    square = denormalize_to_unit(model.eval()(frame.tensor()))
    gray = to_pil_image(square[0]).crop(CONTENT)
    out.mkdir(parents=True, exist_ok=False)
    frame.image.save(out / "01_配准源图.png")
    gray.save(out / "02_生成素描.png")
    vector = sketch_to_svg(np.asarray(gray), cfg.vectorize)
    # Windows 下 OpenCV imwrite 不接受部分中文路径。
    Image.fromarray(vector.binary_lineart).save(out / "03_二值线稿.png")
    (out / "04_矢量线稿.svg").write_text(vector.svg_text, encoding="utf-8")


if __name__ == "__main__":
    project, photo, detector, out = map(Path, sys.argv[1:])
    render(project, photo, detector, out)
