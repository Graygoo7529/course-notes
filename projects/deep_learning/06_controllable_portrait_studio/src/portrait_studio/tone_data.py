"""E3.2：独立的底色、笔画与改宽真值。这里不使用训练光栅器。"""

import math

import numpy as np

from .drawing import Stroke, render, scale_width
from .stroke_data import OPACITY, SIDE, UNSEEN_EDITS, errors, scenes, strokes


FAMILIES = ("short", "parallel", "crossed", "faint")
FACTORS = (1.0, 0.65, *UNSEEN_EDITS)


def _tone(rng: np.random.Generator) -> np.ndarray:
    """连续的明暗与高光，不从待拟合的 4×4 网格插值得到。"""
    y, x = (np.indices((SIDE, SIDE)) + 0.5)/SIDE - 0.5
    angle = rng.uniform(0, 2*math.pi)
    t = x*math.cos(angle) + y*math.sin(angle)
    light = rng.uniform(25, 65)*np.exp(-0.5*((t-rng.uniform(-0.3, 0.3))/0.18)**2)
    slope = rng.uniform(-45, 45)*x + rng.uniform(-45, 45)*y
    return np.clip(np.rint(rng.uniform(85, 185) + light + slope), 0, 255).astype(np.uint8)


def _bundle(rng: np.random.Generator, family: str) -> tuple[Stroke, ...]:
    """跨越整块的弧线，连续路径刻意不同于网络能直接输出的短直线。"""
    angle = rng.uniform(-0.55, 0.55)
    layer = []
    for group in range(1 if family == "parallel" else 2):
        theta = angle + group*rng.uniform(1.1, 1.8)
        u, v = math.cos(theta), math.sin(theta)
        spacing = rng.uniform(5, 8) if family == "parallel" else rng.uniform(7, 11)
        bend = rng.uniform(-9, 9)
        for offset in np.arange(-44+rng.uniform(0, spacing), 44, spacing):
            y = offset + rng.uniform(-1, 1)
            curve = bend + rng.uniform(-2, 2)
            points = []
            for t in range(-48, 49, 4):
                s = y + curve*(t/32)**2
                points.append((32 + t*u - s*v, 32 + t*v + s*u))
            alpha = rng.uniform(0.25, 0.5) if family == "faint" else OPACITY
            layer.append(Stroke(f"arc:{len(layer)}", tuple(points), rng.uniform(1.4, 3.8), alpha))
    return tuple(layer)


def scene_layers(seed: int, per_family: int):
    """保留生成真值的独立路径；只给评价函数使用，不能传入拟合或端点配对。"""
    short = scenes(seed, per_family)
    for index in range(per_family):
        for group, family in enumerate(FAMILIES):
            rng = np.random.default_rng([seed, index, group, 1])
            base = _tone(rng)
            layer = strokes(short[index]) if family == "short" else _bundle(rng, family)
            yield base, layer


def samples(seed: int, per_family: int) -> tuple[np.ndarray, np.ndarray]:
    """按四个类别交错；增加样本数不会改变旧场景。"""
    papers, targets = [], []
    for base, layer in scene_layers(seed, per_family):
        papers.append(base)
        targets.append([render(base, scale_width(layer, k)) for k in FACTORS])
    return np.array(papers), np.array(targets)


def repaint(slots: np.ndarray, paper: np.ndarray, opacity: np.ndarray) -> np.ndarray:
    """一次选笔，每个倍率从保存的 8 位底色重画，不叠在重建稿上。"""
    frames = []
    for scene, base, alpha in zip(slots, paper, opacity, strict=True):
        layer = strokes(scene, alpha)
        frames.append([render(base, scale_width(layer, k)) for k in FACTORS])
    return np.array(frames)


def measurements(output: np.ndarray, truth: np.ndarray, base: np.ndarray,
                 paper: np.ndarray) -> dict[str, np.ndarray]:
    """逐块指标：改宽后是否更像，变化是否正确，去笔层是否仍能看见残影。"""
    mae, response = errors(output, truth)
    diff = base.astype(float) - paper.astype(float)
    grad = [np.abs(np.diff(diff, axis=axis)).mean((1, 2)) for axis in (1, 2)]
    delta = output[:, 1].astype(float) - output[:, 0]
    expected = truth[:, 1].astype(float) - truth[:, 0]
    return {
        "recon": mae[:, 0],
        "edit": mae[:, -len(UNSEEN_EDITS):].mean(1),
        "response": response[:, -len(UNSEEN_EDITS):].mean(1),
        "drift65": np.abs((delta-expected).mean((1, 2))),
        "base_mae": np.abs(diff).mean((1, 2)),
        "base_grad": (grad[0] + grad[1])/2,
    }
