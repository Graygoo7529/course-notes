"""核对两份作者存档中的配对与划分；图板和灰度统计只用训练原稿。"""

from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from face_sketch.config import load_experiment_config
from face_sketch.data.styles import ARCHIVES, STYLE_KEYS, apdrawing_pairs, fs2k_pairs, verified_archive


def check_ap_extras(archive: ZipFile) -> None:
    for name in archive.namelist():
        if not name.startswith("APDrawingDB/data/") or not name.endswith(".png"):
            continue
        key = Path(name).stem
        pts = np.loadtxt(BytesIO(archive.read(f"APDrawingDB/landmark/ALL/{key}.txt")))
        if pts.shape != (5, 2) or not np.all((pts >= 0) & (pts < 512)):
            raise ValueError(f"关键点错误：{key}")
        with Image.open(BytesIO(archive.read(f"APDrawingDB/mask/ALL/{key}.png"))) as mask:
            if mask.size != (512, 512):
                raise ValueError(f"掩膜尺寸错误：{key}")
            mask.load()


def main() -> None:
    paths = load_experiment_config(Path("configs/default.toml")).paths
    out = paths.outputs_dir / "report"
    out.mkdir(exist_ok=True, parents=True)
    board = Image.new("RGB", (1040, 832), "white")
    draw = ImageDraw.Draw(board)
    stats = {}
    for dataset, (_, sha) in ARCHIVES.items():
        with verified_archive(paths.shared_datasets_root, dataset) as archive:
            if dataset == "apdrawing":
                check_ap_extras(archive)
                pairs = apdrawing_pairs(archive)
            else:
                pairs = fs2k_pairs(archive)
            seen = set()
            counts = Counter()
            for pair in pairs:
                photo = pair.read(archive, target=False)
                sketch = pair.read(archive, target=True)
                if photo.size != sketch.size:
                    raise ValueError(f"配对尺寸不一致：{pair.key}")
                for im in (photo, sketch):
                    digest = hashlib.sha256(im.tobytes()).digest()
                    if digest in seen:
                        raise ValueError(f"像素完全重复：{pair.key}")
                    seen.add(digest)
                source = pair.key.split("/")[0] if dataset == "fs2k" else dataset
                counts[f"{pair.split}/{pair.style}/{source}"] += 1
            gray = {}
            for style in sorted({p.style for p in pairs}):
                train = [p for p in pairs if p.split == "train" and p.style == style]
                samples = train[::max(1, len(train) // 5)][:5]
                values = []
                for p in train:
                    im = p.read(archive, target=True)
                    a = np.asarray(im)
                    values.append([(a >= 235).mean(), (a < 80).mean()])
                    if p in samples:
                        x = samples.index(p) * 208
                        y = STYLE_KEYS.index(style) * 208
                        im.thumbnail((202, 180))
                        board.paste(im, (x + (204 - im.width) // 2, y + 25))
                        draw.text((x + 6, y + 4), style + " / " + p.key.split("/")[-1], font_size=14, fill="black")
                bright, dark = np.mean(values, axis=0).tolist()
                gray[style] = {"n": len(train), "fraction_ge_235": bright, "fraction_lt_80": dark}
            stats[dataset] = {"sha256": sha, "pairs": len(pairs), "counts": counts, "train_sketch": gray}
    board.save(out / "train-samples.jpg", quality=94)
    report = json.dumps(stats, indent=2)
    (out / "style-data.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
