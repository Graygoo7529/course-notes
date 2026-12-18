"""E3.2 合成对照与 M3 生成稿诊断共用的拟合配方。"""

import numpy as np
import torch
from torch import Tensor

from .strokenet import InkMode, StrokeNet, fit_layer, normalize_ink, tone_controls


# 前五组只换底色，之后分别检查墨量、输入归一化、选笔时机和笔数预算。
METHODS: dict[str, tuple[str, InkMode, bool]] = {
    # 名称          底色       墨量模式   归一化输入
    "white":       ("white", "fixed",  False),
    "mean":        ("mean",  "fixed",  False),
    "q90":         ("q90",   "fixed",  False),
    "joint":       ("joint", "fixed",  False),
    "oracle":      ("true",  "fixed",  False),
    "white_ink":   ("white", "learn",  False),
    "joint_ink":   ("joint", "learn",  False),
    "norm_ink":    ("joint", "learn",  True),
    "soft":        ("joint", "soft",   False),
    "norm_soft":   ("joint", "soft",   True),
    "locked_soft": ("q90",   "soft",   True),
    "norm_budget": ("joint", "budget", True),
}


@torch.no_grad()
def prepare_inputs(model: StrokeNet, gray: Tensor) -> tuple[dict[bool, Tensor], dict[str, Tensor | None]]:
    controls = tone_controls(gray)
    initial = {False: model(gray), True: model(normalize_ink(gray, controls))}
    return initial, {"white": None, "mean": tone_controls(gray, mean=True), "q90": controls, "joint": controls}


def fit_batches(start: Tensor, frames: Tensor, base: Tensor | None, *, learn_base: bool,
                ink: InkMode, steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    batch = 32 if frames.is_cuda else 4
    results = []
    for i in range(0, len(frames), batch):
        sl = slice(i, i + batch)
        layer = fit_layer(start[sl], frames[sl], steps, base=None if base is None else base[sl],
                          learn_base=learn_base, ink=ink)
        results.append(layer)
    geometry, tone, opacity = (torch.cat(parts) for parts in zip(*results, strict=True))
    if ink == "budget":
        torch.testing.assert_close(geometry[..., 6].sum((1, 2, 3)), (start[..., 6] >= 0.5).to(start).sum((1, 2, 3)))
    elif ink != "soft":
        torch.testing.assert_close(geometry[..., 6].bool(), start[..., 6] >= 0.5)
    for value in (geometry, tone, opacity):
        if not torch.isfinite(value).all():
            raise FloatingPointError("非有限笔画或底色")
    return geometry.cpu().numpy(), (255*tone).round().byte().cpu().numpy(), opacity.cpu().numpy()
