"""从配准人像的语义分区构造侧发草稿。输出是待核对的轮廓提案，不是旧工程的写入权限。"""

from dataclasses import dataclass
import re
import unicodedata

import numpy as np
from PIL import Image, ImageFilter

from .assets import Canvas
from .drawing import write_region

WAVE_SCALE = 0.21


@dataclass(frozen=True)
class Landmarks:
    left: float
    right: float
    eye_y: float
    eye_span: float
    crown: float
    chin: float
    side_coverage: float

    def side_distance(self, width: int) -> np.ndarray:
        """距中央保留带的有符号水平距离，以眼距为单位；负值不可写。"""
        x = np.arange(width)
        return np.maximum(self.left+0.32*self.eye_span-x, x-(self.right-0.32*self.eye_span))/self.eye_span


@dataclass(frozen=True)
class Proposal:
    anchors: Landmarks
    lock: np.ndarray
    mask: np.ndarray
    straight: np.ndarray
    wave: np.ndarray


@dataclass(frozen=True)
class HairIntent:
    """短发延长实验的语义参数。百分比相对于第 14 章的波浪振幅，并非卷曲概率。"""
    length: str
    wave_pct: int
    below_ears: bool

    def __post_init__(self) -> None:
        if self.length not in ("唇线", "下巴") or type(self.wave_pct) is not int or not 0 <= self.wave_pct <= 100:
            raise ValueError("只支持唇线或下巴，波浪强度为 0～100 的整数百分比")
        if self.below_ears and (not self.wave_pct or self.length != "下巴"):
            raise ValueError("耳下起弯需要留到下巴且波浪强度大于零")


def parse_hair(text: str) -> HairIntent:
    """只编译独立草稿提案；不接受其他未处理分句，也不让 say 获得重绘权限。"""
    value = unicodedata.normalize("NFKC", text).strip()
    match = re.fullmatch(
        r"(?:两侧)?头发留到(唇线|下巴),((?:从)?耳下开始)?"
        r"(直发|轻微波浪|明显波浪|波浪强度([0-9]{1,3})%)(?:,眼睛不要动)?[。.]?", value)
    if not match:
        raise ValueError("请明确长度和弯曲程度，例如“两侧头发留到下巴，耳下开始明显波浪”")
    length, onset, kind, percentage = match.groups()
    strength = int(percentage) if percentage else {"直发": 0, "轻微波浪": 50, "明显波浪": 100}[kind]
    return HairIntent(length, strength, bool(onset))


@dataclass(frozen=True)
class HairGeometry:
    tip_y: float
    amplitude: float
    onset_y: float | None = None


def resolve_hair(intent: HairIntent, head: Landmarks, labels: np.ndarray) -> HairGeometry:
    """语义锚点落在当前画布上。没有证据时不借另一个部位的坐标。"""
    tip = head.chin
    if intent.length == "唇线":
        lips = np.nonzero(np.isin(labels, (10, 11, 12)))[0]
        if len(lips) < 10:
            raise ValueError("未可靠定位唇线")
        tip = float(np.median(lips))
        if not head.eye_y < tip < head.chin:
            raise ValueError("未可靠定位唇线")
    onset = None
    if intent.below_ears:
        ears = [np.nonzero(labels == i)[0] for i in (8, 9)]
        if min(map(len, ears)) < 10:
            raise ValueError("未可靠定位双耳")
        bottoms = [float(np.percentile(ear, 99)) for ear in ears]
        onset = max(bottoms)
        if min(bottoms) <= head.eye_y or onset >= tip-0.45*head.eye_span:
            raise ValueError("耳下空间不足，请核对起弯位置")
    return HairGeometry(tip, WAVE_SCALE*(intent.wave_pct/100), onset)


def locate(labels: np.ndarray, hair: np.ndarray) -> Landmarks:
    """用眼距作尺度，不依赖人物编号或逐图控制点。仅适用本项目的正面配准裁剪。"""
    if (labels.shape != hair.shape or labels.ndim != 2 or not labels.size or hair.dtype != np.bool_
            or labels.dtype != np.uint8 or labels.max() >= 19):
        raise ValueError("需要与画稿对齐的 19 类分割")
    eyes = []
    for label in (4, 5):
        y, x = np.nonzero(labels == label)
        if len(x) < 10:
            raise ValueError("未定位到双眼")
        eyes.append((float(x.mean()), float(y.mean())))
    (xl, yl), (xr, yr) = sorted(eyes)
    span = xr-xl
    if not 0.18*labels.shape[1] < span < 0.36*labels.shape[1] or abs(yl-yr) > span*0.15:
        raise ValueError("双眼未可靠对齐")
    eye_y = (yl+yr)/2
    y, x = np.indices(labels.shape)
    skin = labels == 1
    head = hair & (y < eye_y)
    cheek = skin & (np.abs(y-eye_y) < 0.33*span)
    if min(cheek.sum(), head.sum()) < span**2/4:
        raise ValueError("发顶或面部样本不足")
    left, right = np.percentile(x[cheek], [1, 99]).tolist()
    chin = float(np.percentile(y[skin], 99.9))
    crown = float(np.percentile(y[head], 1))
    if not (left < xl < xr < right and eye_y-crown > span and chin-eye_y > span):
        raise ValueError("头部几何不可靠")
    band = (y > eye_y + 0.45*(chin-eye_y)) & (y < chin-0.15*span)
    return Landmarks(left, right, eye_y, span, crown, chin, float((labels[band] == 13).mean()))


def bundles(head: Landmarks, geometry: HairGeometry):
    """同一组连续曲线既供第 16 章起稿，也供 E7 计算切线监督。"""
    rng = np.random.default_rng(2026)
    d = head.eye_span
    t = np.linspace(0, 1, 120)
    for side, temple in ((-1, head.left), (1, head.right)):
        for i in range(18):
            u = i/17
            start = head.crown+(head.eye_y-head.crown)*(0.13+0.30*u)
            end = geometry.tip_y+d*(0.11-0.23*u+rng.uniform(-0.12, 0.12))
            y = start+(end-start)*t
            # 中段向外让出脸形，末端随下颌轻微内扣。相邻发束共享大波浪但不完全重合。
            edge = 0.43-0.46*u-0.78*(1-t)**7-0.26*t**5
            sweep = np.sin((1.24+side*0.05)*np.pi*(y-head.eye_y)/d + 1.1*u + side*0.29)
            if geometry.onset_y is not None:
                ramp = np.clip((y-geometry.onset_y)/(0.22*d), 0, 1)
                sweep *= ramp*ramp*(3-2*ramp)
            # 内侧留连续的底色；让外侧轮廓承担主要起伏，避免整束同时弯进锁区。
            x = temple+side*d*(edge+geometry.amplitude*sweep*(1-0.65*u)*np.sin(np.pi*t)**0.7
                               +0.032*np.sin(6*t+3*u)+rng.uniform(-0.08, 0.08)*t)
            yield np.column_stack((x, y)), side, int(rng.integers(41, 86))


def _locks(base: np.ndarray, head: Landmarks, geometry: HairGeometry) -> tuple[np.ndarray, np.ndarray]:
    """由鬓角向下铺带状发束。振幅以眼距为单位；重用随机序列以隔离弯曲的作用。"""
    import cv2

    sketch = base.copy()
    support = np.zeros(base.shape[:2], np.uint8)
    for path, side, tone in bundles(head, geometry):
        points = np.rint(path).astype(np.int32)
        for width, shade, trim in ((14, tone, 7), (7, tone+18, 4), (3, tone+40, 2), (1, 52, 0)):
            segment = points[:len(points)-trim].copy()
            segment[:, 0] += round((width-7)*0.36)*side
            thickness = max(1, round(width*head.eye_span/100))
            cv2.polylines(sketch, [segment], False, (shade,)*3, thickness, cv2.LINE_AA)
            cv2.polylines(support, [segment], False, 1, thickness+2)
    return sketch, support.astype(bool)


def propose(canvas: Canvas, labels: np.ndarray) -> Proposal:
    """新增长发和波浪共用一个允许区。脸、五官、颈部和衣领不参与两侧延长。"""
    head = locate(labels, canvas.hair)
    if head.side_coverage > 0.08:
        raise ValueError("下颌附近已有较多头发，不能按短发延长")
    straight, a = _locks(canvas.base, head, HairGeometry(head.chin, 0))
    wave, b = _locks(canvas.base, head, HairGeometry(head.chin, WAVE_SCALE))
    # 两眼上方保留正中的刘海和原分缝；不要把发丝之间的镂空误认作侧发。
    middle = head.side_distance(labels.shape[1]) < 0
    lock = canvas.lock | ~np.isin(labels, (0, 8, 9, 13)) | middle
    radius = round(0.14*head.eye_span)
    mask = np.asarray(Image.fromarray(a | b).filter(ImageFilter.MaxFilter(2*radius+1))) & ~lock
    if min(np.sum(m & mask) for m in (a, b)) < head.eye_span**2:
        raise ValueError("可用的侧发区域不足")
    return Proposal(head, lock, mask, write_region(canvas.base, straight, mask, lock),
                    write_region(canvas.base, wave, mask, lock))


def draw_guide(base: np.ndarray, proposal: Proposal, geometry: HairGeometry) -> np.ndarray:
    """所有语义变体使用同一侧发实验范围。移动曲线不扩大可写区。"""
    head = proposal.anchors
    if geometry.tip_y == head.chin and geometry.onset_y is None:
        if geometry.amplitude == 0:
            return proposal.straight
        if geometry.amplitude == WAVE_SCALE:
            return proposal.wave
    sketch, _ = _locks(base, head, geometry)
    if geometry.onset_y is not None:
        # 粗笔的圆头和抗锯齿也可能越过起弯线。
        stop = int(np.ceil(geometry.onset_y))
        sketch[:stop] = proposal.straight[:stop]
    return write_region(base, sketch, proposal.mask, proposal.lock)
