"""E3 合成短线。真值从已知元素经原有 NumPy 画笔生成，不取网络预测或训练光栅器的输出。"""

import math

import numpy as np

from .drawing import Stroke, render, scale_width


SIDE, CELL = 64, 8
GRID = SIDE // CELL
OPACITY = 0.8
PAPER = np.full((SIDE, SIDE), 255, dtype=np.uint8)
TRAIN_EDITS = (0.65, 1.25)
UNSEEN_EDITS = (0.80, 1.10)


def _line(x: float, y: float, angle: float, length: float, width: float) -> tuple:
    return x, y, math.cos(2*angle), math.sin(2*angle), length, width, 1.0


def simple_scenes() -> np.ndarray:
    """6 个单笔块与 2 个同格交叉块。"""
    labels = np.zeros((8, GRID, GRID, 2, 7), dtype=np.float32)
    for i, degrees in enumerate((0, 90, 25, -45, 65, -10, 0, 40)):
        col, row = 2+i%4, 2+i//4
        x, y = col*CELL + 2.5+i%3, row*CELL + 5.5-i%3
        angle = math.radians(degrees)
        labels[i, row, col, 0] = _line(x, y, angle, 9+i%5, 1.6+0.5*(i%6))
        if i >= 6:
            labels[i, row, col, 1] = _line(x, y, angle+math.pi/2, 13, 3.4)
    return labels


def scenes(seed: int, count: int) -> np.ndarray:
    """每 8 块含 1 块单笔、3 块散线、4 块带交叉的散线。允许笔端伸出画布。"""
    rng = np.random.default_rng(seed)
    labels = np.zeros((count, GRID, GRID, 2, 7), dtype=np.float32)
    for i, scene in enumerate(labels):
        n = 1 if i % 8 == 0 else rng.integers(4, 15)
        for j, cell in enumerate(rng.choice(GRID**2, n, replace=False)):
            row, col = divmod(int(cell), GRID)
            x, y = rng.uniform(1, CELL-1, 2) + np.array([col, row])*CELL
            angle = rng.uniform(0, math.pi)
            scene[row, col, 0] = _line(x, y, angle, rng.uniform(7, 14), rng.uniform(1.4, 4.4))
            if j == 0 and i % 2:
                scene[row, col, 1] = _line(x, y, angle+rng.uniform(1, 2.1),
                                          rng.uniform(7, 14), rng.uniform(1.4, 4.4))
    return labels


def strokes(scene: np.ndarray, opacity: np.ndarray | None = None) -> tuple[Stroke, ...]:
    """硬选择一次后使用网格槽号作稳定 ID。输出可直接交给 drawing.scale_width。"""
    slots = scene.reshape(-1, 7)
    if opacity is not None and opacity.shape != scene.shape[:-1]:
        raise ValueError("不透明度与笔画槽不匹配")
    selected = []
    for i in np.flatnonzero(slots[:, 6] >= 0.5):
        x, y, c, s, length, width, _ = map(float, slots[i])
        angle = 0.5*math.atan2(s, c)
        dx, dy = math.cos(angle)*length/2, math.sin(angle)*length/2
        alpha = OPACITY if opacity is None else float(opacity.flat[i])
        selected.append(Stroke(f"slot:{i}", ((x-dx, y-dy), (x+dx, y+dy)), width, alpha))
    return tuple(selected)


def images(labels: np.ndarray, factors: tuple[float, ...]) -> np.ndarray:
    """[场景, 倍率, 高, 宽]，同一场景共享笔层，每次从白纸重画。"""
    return np.array([[render(PAPER, scale_width(layer, k)) for k in factors]
                     for layer in map(strokes, labels)])


def single_errors(pred: np.ndarray, truth: np.ndarray) -> dict:
    """仅当真值与硬预测都是单笔才有唯一配对。分母与漏检/多检另计。"""
    widths, paths = [], []
    singles = 0
    for actual, expected in zip(map(strokes, pred), map(strokes, truth), strict=True):
        if len(expected) != 1:
            continue
        singles += 1
        if len(actual) != 1:
            continue
        widths.append(abs(actual[0].width/expected[0].width - 1))
        a, b = np.array(actual[0].points), np.array(expected[0].points)
        paths.append(min(np.linalg.norm(a-order, axis=1).mean() for order in (b, b[::-1])))
    return {"singles": singles, "matched": len(widths),
            "width_relative_median": float(np.median(widths)) if widths else None,
            "endpoint_px_mean": float(np.mean(paths)) if paths else None}


def errors(pred: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """第 0 列是原宽。返回逐场景逐倍率的画面 MAE、相对各自原宽的变化量 MAE。"""
    residual = pred.astype(np.float32) - truth.astype(np.float32)
    response = residual[:, 1:] - residual[:, :1]
    return np.abs(residual).mean(axis=(-2, -1)), np.abs(response).mean(axis=(-2, -1))


def crossing_gaps(labels: np.ndarray, target: np.ndarray, edited: np.ndarray) -> dict:
    """已知交叉的四臂各取一点。只检查真值四点都有墨的场景，不将其解释成拓扑断裂率。"""
    tested = missing = 0
    for scene, ref, result in zip(labels, target, edited, strict=True):
        for pair in scene[scene[..., 1, 6] == 1]:
            arms = []
            for line in strokes(pair):
                a, b = np.array(line.points)
                arms.extend([0.85*a + 0.15*b, 0.15*a + 0.85*b])
            xy = np.floor(arms).astype(int)
            if (xy < 0).any() or (xy >= SIDE).any():
                continue
            x, y = xy.T
            if (ref[y, x] < 160).all():
                tested += 1
                missing += int((result[y, x] >= 160).any())
    return {"crossings_checked": tested, "missing_arm": missing}
