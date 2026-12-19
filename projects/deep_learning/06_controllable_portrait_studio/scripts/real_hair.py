"""真实发区小试：仅凭照片方向与覆盖，学习配准画师稿的无向切线；不使用合成发型。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from portrait_studio.drawing import hair_direction
from portrait_studio.hairstyle import locate
from portrait_studio.parsing import PARSER_SHA, load_parser, parse, regions
from portrait_studio.validation import PAIRS_HASH, TRAIN_HASH, portrait, training_pairs, validation_pairs
if __package__:
    from .prepare_structure import SIZE
else:
    from prepare_structure import SIZE


def directions(image: Image.Image, mask: np.ndarray) -> np.ndarray:
    """先在原分辨率估计结构张量，按相干性加权再缩小，不对角度直接平均。"""
    gray = np.asarray(image.convert("L"), dtype=float)/255
    theta, coherence = hair_direction(gray)
    weighted = mask * coherence
    full = np.stack((mask, weighted*np.cos(2*theta), weighted*np.sin(2*theta)), -1)
    return cv2.resize(full.astype(np.float32), SIZE, interpolation=cv2.INTER_AREA).transpose(2, 0, 1)


def data(root: Path, parser: Path, device: str, out: Path) -> dict:
    net = load_parser(parser, device)
    splits = {}
    for split, loader in (("train", training_pairs), ("val", validation_pairs)):
        ids, photos, targets, sides = [], [], [], []
        for pair in loader(root):
            photo = portrait(pair.photo)
            labels = parse(net, photo)
            hair, lock, _ = regions(labels, labels)
            head = locate(labels, hair)
            mask = hair & ~lock
            ids.append(pair.subject)
            photos.append(directions(photo, mask))
            targets.append(directions(portrait(pair.sketch), mask))
            sides.append(head.eye_y if head.side_coverage > 0.08 else None)
        path = out/f"{split}.npz"
        np.savez_compressed(path, photo=np.stack(photos), sketch=np.stack(targets))
        splits[split] = dict(ids=ids, eye_y=sides, sha256=sha256(path.read_bytes()).hexdigest())
    return splits


def angular_error(direction: Tensor, target: Tensor, mask: Tensor) -> list[float | None]:
    """逐人平均，先固定参考有效像素，再比较方法。无方向的预测不通过删点得利。"""
    cosine = F.cosine_similarity(direction, target, dim=1)
    ang = torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))/2
    angles = torch.where(direction.norm(dim=1) < 1e-6, 90., ang)
    count = mask.sum((1, 2))
    avg = (angles*mask).sum((1, 2))/count.clamp_min(1)
    return [float(v) if n else None for v, n in zip(avg.tolist(), count.tolist(), strict=True)]


def network() -> nn.Module:
    return nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 2, 1))


def load(path: Path, device: str) -> tuple[Tensor, Tensor, Tensor]:
    with np.load(path) as z:
        x = torch.tensor(z["photo"], device=device)
        y = torch.tensor(z["sketch"][:, 1:], device=device)
    reliable = (x[:, 0] >= .95) & (y.norm(dim=1) >= .5)
    return x, F.normalize(y, dim=1), reliable


def run(baseline: Path, parser: Path, out: Path, device: str, steps: int) -> None:
    if steps < 1:
        raise ValueError("训练步数必须为正")
    out.mkdir(parents=True, exist_ok=False)
    splits = data(baseline, parser, device, out)
    train, goal, mask = load(out/"train.npz", device)
    x, y, valid = load(out/"val.npz", device)
    # 使用第 19 章已有的下颌覆盖门槛，不看新方法结果选人。
    starts = [h if h is not None else 480 for h in splits["val"]["eye_y"]]
    rows = (torch.arange(SIZE[1], device=device)+.5)*480/SIZE[1]
    side = valid & (rows[None, :, None] > x.new_tensor(starts)[:, None, None])
    vertical = torch.zeros_like(y)
    vertical[:, 0] = -1
    # 补充非学习对照：在开发集上比较过不同窗口，另报 7×7 双角平滑。
    predictions = {"vertical": vertical, "photo": x[:, 1:], "smooth": F.avg_pool2d(x[:, 1:], 7, 1, 3)}
    info: dict = dict(parser=PARSER_SHA, sources=[TRAIN_HASH, PAIRS_HASH], splits=splits,
                steps=steps, models={}, torch=str(torch.__version__))
    torch.backends.cudnn.deterministic = True
    for seed in (42, 1024, 2026):
        torch.manual_seed(seed)
        model = network().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        order = torch.randint(len(train), (steps, 8), device=device)
        for ids in order:
            pred = model(train[ids])
            delta = (pred-goal[ids]).square().sum(1)
            loss = (delta*mask[ids]).sum()/mask[ids].sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        path = out/f"flow-{seed}.pt"
        torch.save(model.state_dict(), path)
        restored = network().to(device).eval()
        restored.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        with torch.no_grad():
            field = restored(x)
            torch.testing.assert_close(field, model(x), rtol=0, atol=0)
        predictions[str(seed)] = field
        info["models"][seed] = dict(sha256=sha256(path.read_bytes()).hexdigest(), loss=loss.item())
    for name, region in (("hair", valid), ("side", side)):
        scores = {k: angular_error(v, y, region) for k, v in predictions.items()}
        info[name] = dict(points=region.sum((1, 2)).tolist(), scores=scores)
        for k, values in scores.items():
            seen = [s for s in values if s is not None]
            print(name, k, len(seen), round(float(np.mean(seen)), 3) if seen else "NA")
    (out/"run.json").write_text(json.dumps(info, indent=2, allow_nan=False), "utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--parser", type=Path, required=True)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument("--steps", type=int, default=1000)
    run(**vars(cli.parse_args()))
