"""E7：同一张 CUHK 素描、同一组空间线索，配七种合成目标。只读训练和验证划分。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from portrait_studio.assets import SPLIT_HASH
from portrait_studio.hairstyle import HairGeometry, HairIntent, Landmarks, bundles, locate, parse_hair, resolve_hair
from portrait_studio.parsing import PARSER_SHA, load_parser, parse, regions
from portrait_studio.validation import PAIRS_HASH, TRAIN_HASH, portrait, training_pairs, validation_pairs
if __package__:
    from .evaluate_sidehair import STUDY
else:
    from evaluate_sidehair import STUDY


SIZE = (96, 120)


def target(head: Landmarks, geometry: HairGeometry, allowed: np.ndarray) -> np.ndarray:
    """在原尺寸累积轨迹双角。先平均无向切线再缩小，交叉处的向量长度反映一致性。"""
    ink = np.zeros(allowed.shape, np.uint8)
    field = np.zeros((*allowed.shape, 3), np.float32)
    for path, _, _ in bundles(head, geometry):
        points = np.rint(path).astype(np.int32)
        cv2.polylines(ink, [points], False, 1, max(1, round(0.09*head.eye_span)))
        dx, dy = np.gradient(path, axis=0).T
        angle = 2*np.arctan2(dy, dx)
        x, y = points.T
        keep = (x >= 0) & (x < ink.shape[1]) & (y >= 0) & (y < ink.shape[0])
        tangent = np.column_stack((np.ones_like(angle), np.cos(angle), np.sin(angle)))
        np.add.at(field, (y[keep], x[keep]), tangent[keep])
    field = np.asarray(cv2.GaussianBlur(field, (0, 0), head.eye_span*0.04), dtype=np.float32)
    field /= np.maximum(field[..., :1], 1e-6)
    field *= (ink.astype(bool) & allowed)[..., None]
    return cv2.resize(field, SIZE, interpolation=cv2.INTER_AREA).transpose(2, 0, 1)


def features(sketch: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, Landmarks, np.ndarray]:
    """不读取目标文本或发束曲线；同一人物始终提供全部可用锚点。"""
    hair, lock, _ = regions(labels, labels)
    h = locate(labels, hair)
    if h.side_coverage > 0.08:
        raise ValueError("下颌附近已有较多头发")
    lip = resolve_hair(HairIntent("唇线", 0, False), h, labels).tip_y
    ear = resolve_hair(HairIntent("下巴", 100, True), h, labels).onset_y
    assert ear is not None
    # 没有输入随目标变化的掩膜，也没有用七张目标的并集生成允许区。
    allowed = ~lock & np.isin(labels, (0, 8, 9, 13)) & (h.side_distance(labels.shape[1]) >= 0)
    y, x = np.indices(labels.shape)
    channels = [1-sketch/255, hair, allowed, (x-(h.left+h.right)/2)/h.eye_span]
    for ref in (h.eye_y, ear, lip, h.chin, h.crown):
        channels.append(np.clip((y-ref)/h.eye_span, -2, 2))
    inputs = cv2.resize(np.stack(channels, -1).astype(np.float32), SIZE, interpolation=cv2.INTER_AREA)
    return inputs.transpose(2, 0, 1), h, allowed


def example(sketch: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inputs, h, allowed = features(sketch, labels)
    geometries = [resolve_hair(parse_hair(text), h, labels) for text in STUDY.values()]
    return inputs, np.stack([target(h, g, allowed) for g in geometries])


def run(baseline: Path, parser: Path, out: Path, device: str) -> None:
    net = load_parser(parser, device)
    out.mkdir(parents=True, exist_ok=False)
    report: dict = dict(split=SPLIT_HASH, parser=PARSER_SHA, size=SIZE, classes=list(STUDY))
    for split, loader, digest in (("train", training_pairs, TRAIN_HASH), ("val", validation_pairs, PAIRS_HASH)):
        ids, inputs, targets = [], [], []
        rejected = {}
        for pair in loader(baseline):
            labels = parse(net, portrait(pair.photo))
            sketch = np.asarray(portrait(pair.sketch).convert("L"))
            try:
                x, y = example(sketch, labels)
            except ValueError as exc:
                rejected[pair.subject] = str(exc)
                continue
            ids.append(pair.subject)
            inputs.append(x)
            targets.append(y)
        path = out/f"{split}.npz"
        np.savez_compressed(path, inputs=np.stack(inputs), targets=np.stack(targets))
        report[split] = dict(subjects=ids, rejected=rejected, source=digest, sha256=sha256(path.read_bytes()).hexdigest())
        print(split, len(ids), "rejected", len(rejected), flush=True)
    (out/"data.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--parser", type=Path, required=True)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    run(**vars(cli.parse_args()))
