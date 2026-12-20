"""发束材质层：同一方向场，三种落笔方式。在固定底稿上选强度，不改变轮廓或逐笔对象。"""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

from .drawing import hair_direction
from .hairstyle import Landmarks
from .planning import FINISHES, Refusal


@dataclass(frozen=True)
class Finish:
    medium: str
    goal: str
    strength: int


def design(action: str, strength: int, medium: str) -> Finish:
    """默认随整张画选笔；明确要求局部换材质时只换发区画法。"""
    if action not in FINISHES or type(strength) is not int or strength not in (1, 2):
        raise ValueError("未知发束效果或强度")
    override, goal = FINISHES[action]
    return Finish(override or medium, goal, strength)


def _noise(shape: tuple[int, int], scale: int, seed: int) -> np.ndarray:
    h, w = shape
    z = np.random.default_rng(seed).standard_normal((h//scale+1, w//scale+1))
    return np.asarray(Image.fromarray(z.astype("float32")).resize((w, h), Image.Resampling.BICUBIC))


def _bands(base: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """沿无向流场双向积分两种尺度的噪声，得到同向的宽发束和细排线，不逐根随机贴线。"""
    y, x = np.nonzero(mask)
    gray = np.asarray(Image.fromarray(base).convert("L"), dtype=float)/255
    theta, confidence = hair_direction(gray)
    # 平涂处几乎没有梯度。用发区宽度估计头顶弧线，两侧自然转为近竖直。
    cx = (x.min()+x.max())/2
    radius = max(1, np.ptp(x)*0.5)
    u, v = (x-cx)/radius, (y-y.min())/radius
    arc = np.arctan2(u*1.35, np.maximum(0.1, 1-v))
    weight = np.clip(confidence[mask]*1.25, 0, 0.78)
    field = (1-weight)*np.exp(2j*arc) + weight*np.exp(2j*theta[mask])
    angle = np.angle(field)*0.5
    vx, vy = np.zeros_like(gray), np.zeros_like(gray)
    vx[mask], vy[mask] = np.cos(angle), np.sin(angle)
    texture = np.stack((_noise(mask.shape, 6, 1701), _noise(mask.shape, 1, 1702)), axis=-1)
    total = texture[mask].astype(float)
    norm = np.ones(len(x))
    for sign in (-1, 1):
        px, py = x.astype(float), y.astype(float)
        dx, dy = sign*vx[mask], sign*vy[mask]
        live = np.ones(len(x), dtype=bool)
        for step in range(1, 38):
            px += dx
            py += dy
            ix = np.rint(px).astype(int).clip(0, mask.shape[1]-1)
            iy = np.rint(py).astype(int).clip(0, mask.shape[0]-1)
            tx, ty = vx[iy, ix], vy[iy, ix]
            dot = dx*tx + dy*ty
            live &= (np.abs(dot) > 0.45) & (px >= 0) & (px < mask.shape[1]) & (py >= 0) & (py < mask.shape[0])
            dx, dy = tx*np.sign(dot), ty*np.sign(dot)
            amount = live*(1-step/38)
            total += texture[iy, ix]*amount[:, None]
            norm += amount
    values = total/norm[:, None]
    scaled = (values-values.mean(axis=0))/np.maximum(values.std(axis=0), 1e-6)
    # 在头顶两侧组织连续弧形受光面，避免把每个随机亮点都画成高光。
    crest = v - 0.44*u*u - 0.12*u
    light = np.exp(-((crest-0.20)/0.21)**2) + 0.42*np.exp(-((crest-1.18)/0.38)**2)
    return scaled[:, 0], scaled[:, 1], light


def _ramp(a: np.ndarray) -> np.ndarray:
    t = np.clip(a, 0, 1)
    return t*t*(3-2*t)


def paint_finish(base: np.ndarray, mask: np.ndarray, recipe: Finish,
                 *, sidehair: Landmarks | None = None) -> np.ndarray:
    """发束在原底稿之上、显式笔画之下。可写区内侧羽化，不能跨过锁区。"""
    if not mask.any():
        raise ValueError("没有可用的发区")
    bundle, fine, crest = _bands(base, mask)
    rgb = base[mask].astype(float)
    tone = rgb.mean(axis=1)
    light = (tone-np.median(tone))/max(16, float(tone.std()))
    # 暗面对过亮的空隙补色，亮面顺着发束走。两种任务不要共享同一加亮预设。
    shade = _ramp(0.67 - 0.34*bundle + 0.12*light)
    if recipe.medium == "pencil":
        hatch = _ramp(0.4 - 0.8*fine)
        dark = shade*(0.35+0.65*hatch)
        highlight = _ramp((0.42*bundle+0.73*fine+0.13*light+0.75*crest-0.38)*0.92)
        ink, glint = np.zeros(3), np.full(3, 177)
    elif recipe.medium == "watercolor":
        dark = shade*0.82
        highlight = _ramp(0.15+0.21*bundle+0.10*light+0.78*crest)
        ink, glint = np.array([10, 18, 46]), np.array([70, 158, 181])
    elif recipe.medium == "comic":
        # 平面阴影与两阶光带；窄过渡避免锯齿。
        dark = _ramp((0.34-bundle)*6)
        ridge = crest+0.22*bundle+0.06*fine+0.08*light
        highlight = 0.38*_ramp((ridge-0.67)*6)+0.62*_ramp((ridge-0.96)*8)
        ink, glint = np.array([8, 8, 18]), np.array([255, 190, 68])
    else:
        raise ValueError("当前媒介没有发束画法")

    if recipe.goal == "shine":
        dark = np.zeros_like(dark)
    elif recipe.goal == "fullness":
        dark = np.maximum(dark, _ramp(0.36+0.27*light))*(1-0.52*crest)
        highlight = np.zeros_like(highlight)
    delta = -np.maximum(rgb-ink, 0)*dark[:, None] + np.maximum(glint-rgb, 0)*highlight[:, None]
    blurred = Image.fromarray(mask.astype("uint8")*255).filter(ImageFilter.GaussianBlur(3))
    delta *= _ramp((np.asarray(blurred)[mask]/255-0.48)/0.50)[:, None]
    # 以可写区平均色阶变化定标，极限由颜料覆盖率限制；纯黑不能凭空压暗。
    target = 7 if recipe.strength == 1 else 17
    gain = min(0.38 if recipe.strength == 1 else 0.80, target/max(1, float(np.abs(delta).mean())))
    if float(np.abs(delta).mean())*gain < target/4:
        if recipe.goal == "fullness":
            raise Refusal("tonal_range", "发区剩余的补暗空间不足以表现该效果，未自动换画法")
        raise Refusal("tonal_range", "现有发区不足以表现该效果，请核对选区；未自动换画法")
    if sidehair is not None:
        # 侧发实验的中央保留带是人为边界而非发际线，局部颜料在半个眼距内逐渐淡出。
        blend = _ramp(sidehair.side_distance(mask.shape[1])/0.5)
        delta *= blend[np.nonzero(mask)[1], None]
    result = base.copy()
    result[mask] = np.rint(rgb+gain*delta).clip(0, 255).astype("uint8")
    return result
