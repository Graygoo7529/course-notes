"""校验 Kaggle CUFS v1，整理 CUHK Student 配对与固定划分，不解包其他数据。"""

import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from face_sketch.config import load_experiment_config
from face_sketch.data import SplitManifest, build_subject_splits
from face_sketch.data.cuhk import match_cuhk, prepare_crop, processed

URL = "https://www.kaggle.com/api/v1/datasets/download/arbazkhan971/cuhk-face-sketch-database-cufs"
SHA256 = "9c06cec0c4792c1c604f357e8da056d558ff0969ebc3efb860318d0f603e2399"


def get_archive(path: Path, download: bool) -> None:
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=90) as response:
            data = response.read(128 * 1024**2)
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("下载内容不是已核实的 Kaggle CUFS v1，请检查版本或手动下载")
        path.write_bytes(data)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"{path} 的 SHA-256 不匹配，未处理")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="缺少原始压缩包时，从 Kaggle 下载研究数据")
    args = parser.parse_args()
    cfg = load_experiment_config(Path("configs/default.toml"))
    paths = cfg.paths
    archive = paths.shared_datasets_root / "cuhk-kaggle-v1.zip"
    get_archive(archive, args.download)
    d = cfg.data
    with ZipFile(archive) as z:
        pairs = match_cuhk(z.namelist())
        if len(pairs) != 188:
            raise ValueError(f"期望 188 对 CUHK 样本，实际 {len(pairs)}")
        split = build_subject_splits(pairs, d.dataset_name, d.train_ratio, d.val_ratio, d.test_ratio, d.split_seed)
        if paths.splits_manifest.exists() and SplitManifest.load_json(paths.splits_manifest) != split:
            raise ValueError("划分与已有清单不符，拒绝覆盖；请检查种子、数据与路径")

        seen: dict[bytes, str] = {}
        train_ids = {p.subject_id for p in split.train}
        target_stats = []
        board = Image.new("RGB", (4 * d.image_size, 6 * (d.image_size + 22)), "white")
        draw = ImageDraw.Draw(board)
        samples = [p.subject_id for p in split.train[:6]]
        for pair in pairs:
            for sketch, name in enumerate((pair.photo_relpath, pair.sketch_relpath)):
                with Image.open(BytesIO(z.read(name))) as src:
                    result = prepare_crop(src, sketch=bool(sketch), size=d.image_size)
                    digest = hashlib.sha256(result.tobytes()).digest()
                    if digest in seen:
                        raise ValueError(f"处理后像素重复：{name} 与 {seen[digest]}")
                    seen[digest] = name
                    dest = processed(paths.processed_data_dir, name)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    result.save(dest)
                    if sketch and pair.subject_id in train_ids:
                        gray = np.array(src.convert("L"))
                        target_stats.append([gray.mean(), (gray >= 235).mean(), (gray < 80).mean()])
                    if pair.subject_id in samples:
                        y = samples.index(pair.subject_id) * (d.image_size + 22)
                        x = sketch * 2 * d.image_size
                        draw.text((x + 4, y + 4), name, fill="black")
                        draw.text((x + d.image_size + 4, y + 4), "Prepared", fill="black")
                        board.paste(src, (x + (d.image_size - src.width) // 2, y + 22))
                        board.paste(result, (x + d.image_size, y + 22))

    split.save_json(paths.splits_manifest)
    with paths.splits_manifest.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("split", "subject_id", "photo", "sketch"))
        for group, rows in (("train", split.train), ("val", split.val), ("test", split.test)):
            writer.writerows((group, r.subject_id, r.photo_relpath, r.sketch_relpath) for r in rows)
    summary = {
        "url": URL, "sha256": SHA256, "train": len(split.train), "val": len(split.val), "test": len(split.test),
        "unique_processed_images": len(seen),
        "raw_train_sketch": dict(zip(("mean_gray", "fraction_ge_235", "fraction_lt_80"),
                                     np.mean(target_stats, axis=0).tolist(), strict=True)),
    }
    paths.outputs_dir.mkdir(exist_ok=True, parents=True)
    board.save(paths.outputs_dir / "cuhk_preview.png")
    report = json.dumps(summary, indent=2)
    (paths.outputs_dir / "cuhk_audit.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
