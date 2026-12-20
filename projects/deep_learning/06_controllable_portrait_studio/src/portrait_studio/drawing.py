"""黑色软笔的半高全宽渲染与基于结构张量的发丝候选。"""

from dataclasses import dataclass, replace
import math

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class Stroke:
    id: str
    points: tuple[tuple[float, float], ...]
    width: float
    opacity: float


def scale_width(strokes: tuple[Stroke, ...], factor: float) -> tuple[Stroke, ...]:
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("线宽倍率必须为正且有限")
    return tuple(replace(s, width=s.width * factor) for s in strokes)


def _paint(image: np.ndarray, stroke: Stroke, writable: np.ndarray | None,
           highlight: tuple[float, float, float] | None) -> bool:
    """仅渲染包围盒；4 倍线宽以外的高斯覆盖率小于 2^-64。返回本笔是否产生可见变化。"""
    xs, ys = zip(*stroke.points)
    pad = 4 * stroke.width
    left, right = max(0, math.floor(min(xs)-pad)), min(image.shape[1], math.ceil(max(xs)+pad))
    top, bottom = max(0, math.floor(min(ys)-pad)), min(image.shape[0], math.ceil(max(ys)+pad))
    if left >= right or top >= bottom:
        return False
    patch = image[top:bottom, left:right]
    x = np.arange(left, right) + 0.5
    y = np.arange(top, bottom)[:, None] + 0.5
    distance2 = np.full(patch.shape[:2], np.inf)
    for (x0, y0), (x1, y1) in zip(stroke.points, stroke.points[1:]):
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((x - x0) * dx + (y - y0) * dy) / max(dx*dx + dy*dy, 1e-12), 0, 1)
        distance2 = np.minimum(distance2, (x - x0 - t*dx)**2 + (y - y0 - t*dy)**2)
    ink = stroke.opacity * np.exp(-4 * np.log(2) * distance2 / stroke.width**2)
    if writable is not None:
        ink *= writable[top:bottom, left:right]
    before = np.rint(patch)
    if highlight is not None:
        # 深色水彩和漫画发区用有色高光。每通道随覆盖率单调变亮，缩细时反向。
        patch += (255 - patch)*ink[:, :, None]*highlight
    else:
        patch *= 1 - (ink[:, :, None] if patch.ndim == 3 else ink)
    return bool(np.any(before != np.rint(patch)))


def render(base: np.ndarray, strokes: tuple[Stroke, ...], *, writable: np.ndarray | None = None,
           require_visible: bool = False, highlight: tuple[float, float, float] | None = None) -> np.ndarray:
    """灰度或 RGB 底稿。折线各段取最短距离，一根笔在接头处只上一次墨。"""
    if writable is not None and (writable.shape != base.shape[:2] or writable.dtype != np.bool_):
        raise ValueError("可写区必须是同一画布上的布尔掩膜")
    image = base.astype(np.float64)
    for stroke in strokes:
        if not _paint(image, stroke, writable, highlight) and require_visible:
            raise ValueError(f"{stroke.id} 没有可见覆盖，请调整选区或笔触参数")
    return np.rint(image).astype(np.uint8)


def _paper_mean(base: np.ndarray, mask: np.ndarray, radius: int = 7) -> np.ndarray:
    """用同一个方窗求 RGB 总和和有效样本数，常色背景在不规则边缘也不变色。"""
    values = np.dstack((base * mask[:, :, None], mask))
    sums = np.pad(values, ((radius+1, radius), (radius+1, radius), (0, 0)))
    sums = sums.cumsum(axis=0, dtype=np.int64).cumsum(axis=1)
    side = 2*radius+1
    region = sums[side:, side:]-sums[:-side, side:]-sums[side:, :-side]+sums[:-side, :-side]
    return region[:, :, :3] / np.maximum(region[:, :, 3:], 1)


def backdrop(base: np.ndarray, mask: np.ndarray, effect: str) -> np.ndarray:
    """只在背景内铺色，向内羽化。始终以原稿为底，切换效果不反复叠加。"""
    if effect == "reset":
        return base
    y, x = np.indices(mask.shape)
    if effect == "dots":
        dots = ((x+3) % 9 - 4)**2 + ((y+3) % 9 - 4)**2 <= 5
        pigment = np.where(dots[:, :, None], [119, 39, 46], [255, 187, 42])
        amount = 0.78
    elif effect in ("warm", "cool"):
        left, right = ([251, 119, 83], [255, 221, 147]) if effect == "warm" else ([47, 153, 186], [179, 203, 246])
        t = (x / mask.shape[1] + y / mask.shape[0])[:, :, None]/2
        pigment = (1-t)*left + t*right
        amount = 0.48
    elif effect in ("mint", "mint_wash"):
        pigment = np.array([144, 229, 204])
        amount = 0.15 if effect == "mint_wash" else 0.85
    elif effect == "quiet":
        # 归一化卷积：只从可写背景采色，避免把邻近头发和皮肤晕进画纸。
        pigment = _paper_mean(base, mask)
        amount = 0.80
    else:
        pigment = np.array({"white": [255, 255, 255], "blue": [154, 211, 255]}[effect])
        amount = 1 if effect == "white" else 0.85
    blur = Image.fromarray(mask.astype(np.uint8)*255).filter(ImageFilter.GaussianBlur(4))
    weight = np.clip((np.asarray(blur, dtype=float)/255 - 0.5)*2, 0, 1)*mask*amount
    return np.rint(base + (pigment - base.astype(float))*weight[:, :, None]).astype(np.uint8)


def write_region(previous: np.ndarray, candidate: np.ndarray, allowed: np.ndarray,
                 protected: np.ndarray) -> np.ndarray:
    if candidate.shape != previous.shape or allowed.shape != previous.shape[:2] or protected.shape != allowed.shape:
        raise ValueError("图像和掩膜必须在同一画布上")
    if allowed.dtype != np.bool_ or protected.dtype != np.bool_:
        raise ValueError("请先将掩膜显式转换为布尔数组")
    result = previous.copy()
    writable = allowed & ~protected
    result[writable] = candidate[writable]
    return result


def _box_mean(a: np.ndarray, radius: int = 3) -> np.ndarray:
    padded = np.pad(a, radius, mode="edge")
    integral = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    n = 2 * radius + 1
    return (integral[n:, n:] - integral[:-n, n:] - integral[n:, :-n] + integral[:-n, :-n]) / n**2


def hair_direction(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """灰度取值 0～1。结构张量给出沿发丝的无向切线角和方向置信度。"""
    gy, gx = np.gradient(gray)
    xx, yy, xy = (_box_mean(_box_mean(a)) for a in (gx*gx, gy*gy, gx*gy))
    theta = 0.5 * np.arctan2(2*xy, xx-yy) + np.pi/2
    coherence = np.hypot(xx-yy, 2*xy) / (xx+yy+1e-6)
    return theta, coherence


def hair_candidates(base: np.ndarray, writable: np.ndarray, seed: int, limit: int = 480) -> tuple[Stroke, ...]:
    """一次生成并保存有序候选。加密只扩展启用前缀，不重新采样或移动旧线。"""
    gray = np.asarray(Image.fromarray(base).convert("L"), dtype=float) / 255
    theta, coherence = hair_direction(gray)
    weights = writable * (1 - gray) * coherence
    rows, cols = np.nonzero(weights > 0.04)
    rng = np.random.default_rng(seed)
    # 加权无放回排列；置信度低、无方向的区域不强加固定方向排线。
    order = np.argsort(rng.exponential(size=len(rows)) / weights[rows, cols])
    taken = np.zeros_like(writable)
    strokes = []
    h, w = writable.shape
    for index in order:
        row, col = int(rows[index]), int(cols[index])
        if taken[row, col]:
            continue
        center = (col+0.5, row+0.5)
        sides = []
        for sign in (-1, 1):
            x, y = center
            angle = theta[row, col]
            vx, vy = sign * math.cos(angle), sign * math.sin(angle)
            path = []
            for _ in range(int(rng.integers(4, 9))):
                nx, ny = x + 3*vx, y + 3*vy
                if not (0 <= nx < w and 0 <= ny < h and writable[int(ny), int(nx)]):
                    break
                angle = theta[int(ny), int(nx)]
                tx, ty = math.cos(angle), math.sin(angle)
                dot = vx*tx + vy*ty
                if abs(dot) < 0.7 or coherence[int(ny), int(nx)] < 0.08:
                    break
                # 无向场相邻步选同向符号，避免跨越角度边界后折返。
                vx, vy = (tx, ty) if dot >= 0 else (-tx, -ty)
                x, y = nx, ny
                path.append((x, y))
            sides.append(path)
        points = (*reversed(sides[0]), center, *sides[1])
        if len(points) < 5 or gray[row, col] < 0.05:
            continue
        strokes.append(Stroke(f"hair:{len(strokes)+1}", points, 1.6, 0.42))
        taken[max(0, row-2):row+3, max(0, col-2):col+3] = True
        if len(strokes) == limit:
            break
    return tuple(strokes)
