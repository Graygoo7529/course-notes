"""起稿坐标系下的两种先验：原照眼区与人工设计的漫画网点。后者仅用于提出选区。"""

import numpy as np
from PIL import Image, ImageFilter

from .art import Direction, color_pair
from .media import _comic_paper
from .validation import SIZE


EYE_STRENGTH = 0.45


def eye_band(labels: np.ndarray, *, narrow: bool = False) -> Image.Image:
    """沿双眼连线建立包含鼻梁的软带。眼镜或定位不确定时不作去镜假设。"""
    if labels.shape != SIZE[::-1] or np.any(labels == 3):
        raise ValueError("眼周保真需要无眼镜遮挡的正面素描，请核对原照或用普通生成")
    centers = []
    for key in (4, 5):
        y, x = np.nonzero(labels == key)
        if len(x) < 40:
            raise ValueError("无法定位双眼，请重新定格")
        centers.append((np.median(x), np.median(y)))
    (left, a), (right, b) = sorted(centers)
    span = right-left
    if not 65 <= span <= 150 or abs(b-a) > 0.3*span:
        raise ValueError("双眼位置不可靠，请重新定格")
    y, x = np.indices(labels.shape)
    u = (x-left)/span
    v = (y-a-u*(b-a))/span
    if narrow:
        # 第一版胶囊形窗，也是两版共用的固定测量区域。
        distance = np.hypot(np.maximum(np.abs(u-0.5)-0.55, 0), v)
        t = np.clip((0.46-distance)/0.22, 0, 1)
    else:
        # 镜腿可能一直延伸到耳旁，下框低于眼线。用圆角宽带，避开鼻尖和嘴。
        distance = np.hypot(np.maximum(np.abs(u-0.5)-1.12, 0), np.maximum(np.abs(v-0.05)-0.24, 0))
        t = np.clip((0.42-distance)/0.22, 0, 1)
    return Image.fromarray(np.rint(255*t*t*(3-2*t)).astype(np.uint8))


def fuse_eyes(normal: Image.Image, gentle: Image.Image, band: Image.Image, *, sharpen: bool = True) -> Image.Image:
    if normal.size != SIZE or gentle.size != SIZE or band.size != SIZE or band.mode != "L":
        raise ValueError("需要配准的两张素描和眼区")
    if sharpen:
        # 仅补回轻精修稿自身的高频，不从可能含镜框的普通稿提取边缘。
        gentle = gentle.filter(ImageFilter.UnsharpMask(radius=1.6, percent=65, threshold=4))
    return Image.composite(gentle, normal, band)


def dot_evidence(draft: Image.Image, direction: Direction) -> np.ndarray:
    """25×25 邻域中，比较成图的色轴投影与起稿网点相位；常色和单一相位不算证据。"""
    import cv2

    if draft.size != SIZE or direction.texture != "dots" or not direction.palette or "配" not in direction.palette:
        raise ValueError("需要显式双色网点漫画")
    a, b = np.asarray(color_pair(direction.palette), np.float32)
    axis = a-b
    tone = (np.asarray(draft, np.float32)-b) @ axis / (axis @ axis)
    grid = _comic_paper(*np.indices(tone.shape)[::-1], "dots").astype(np.float32)

    def mean(x: np.ndarray) -> np.ndarray:
        return cv2.blur(x, (25, 25))

    m, p = mean(tone), mean(grid)
    variance = mean(tone*tone)-m*m
    covariance = mean(tone*grid)-m*p
    scale = np.sqrt(np.maximum(variance*p*(1-p), 1e-8))
    return np.where(variance > 0.01, covariance/scale, 0)


def review_paper(draft: Image.Image, direction: Direction, photo: np.ndarray, mixed: np.ndarray,
                 direct: np.ndarray, trusted: np.ndarray, locked: np.ndarray) -> np.ndarray:
    """候选不能越过照片轮廓，须由画纸外缘连通并有网点支持，不将其并入默认权限。"""
    import cv2

    safe = (photo == 0) & (mixed == 0) & ~locked
    safe = np.asarray(Image.fromarray(safe).filter(ImageFilter.MinFilter(25)), bool)
    # 成图解析中，帽子、服装易与网点混淆；脸、发、五官等冲突仍然禁止。
    allowed = safe & np.isin(direct, [0, 14, 18]) & (dot_evidence(draft, direction) >= 0.60)
    _, components = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=4)
    border = np.unique(np.concatenate((components[0], components[:, 0], components[:, -1])))
    return allowed & np.isin(components, border) & ~trusted
