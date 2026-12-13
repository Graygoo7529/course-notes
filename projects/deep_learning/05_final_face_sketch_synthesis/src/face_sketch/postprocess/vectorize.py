"""将连续灰度素描转换为抗噪二值线稿与 C^1 光滑分段三次贝塞尔 SVG 矢量图。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from numpy.typing import NDArray

from ..config import VectorizeConfig


@dataclass(frozen=True)
class VectorizeResult:
    binary_lineart: NDArray[np.uint8]
    svg_text: str
    num_subpaths: int
    num_anchors: int

    def save(self, binary_png_path: Path, svg_path: Path) -> None:
        binary_png_path.parent.mkdir(parents=True, exist_ok=True)
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(binary_png_path), self.binary_lineart):
            raise OSError(f"无法写入二值线稿图片: {binary_png_path}")
        svg_path.write_text(self.svg_text, encoding="utf-8")


def extract_binary_lineart(sketch_gray: NDArray[np.uint8], cfg: VectorizeConfig) -> NDArray[np.uint8]:
    """结合高斯邻域自适应阈值、全局白底保护与连通分量面积滤波提取二值线稿（0=黑墨线，255=白纸）。"""
    if sketch_gray.ndim != 2 or sketch_gray.dtype != np.uint8:
        raise ValueError("sketch_gray 须为单通道 H×W uint8 灰度图")

    adaptive_ink = cv2.adaptiveThreshold(
        sketch_gray,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY_INV,
        blockSize=cfg.block_size,
        C=cfg.adaptive_c,
    )
    ink_mask = (adaptive_ink > 0) & (sketch_gray < cfg.white_floor)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask.astype(np.uint8), connectivity=8)
    clean_ink = np.zeros_like(sketch_gray, dtype=np.uint8)
    for label_id in range(1, int(num_labels)):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area >= cfg.min_component_area:
            clean_ink[labels == label_id] = 255

    # 返回标准白底黑线二值图：墨迹为 0，白底为 255
    return np.where(clean_ink > 0, np.uint8(0), np.uint8(255))


def fit_closed_cubic_bezier_path(points: NDArray[np.float64], tension: float = 0.85) -> str:
    """使用 Catmull-Rom 弦切线映射将闭合多边形顶点拟合为 C^1 连续分段三次贝塞尔 SVG 子路径。"""
    n = len(points)
    if n < 3:
        return ""
    if n == 3 or tension <= 0.0:
        coords = " L ".join(f"{pt[0]:.2f},{pt[1]:.2f}" for pt in points[1:])
        return f"M {points[0, 0]:.2f},{points[0, 1]:.2f} L {coords} Z"

    scale = tension / 6.0
    segments: list[str] = [f"M {points[0, 0]:.2f},{points[0, 1]:.2f}"]
    for i in range(n):
        p_prev = points[(i - 1) % n]
        p_curr = points[i]
        p_next = points[(i + 1) % n]
        p_next2 = points[(i + 2) % n]

        c1 = p_curr + scale * (p_next - p_prev)
        c2 = p_next - scale * (p_next2 - p_curr)
        segments.append(
            f"C {c1[0]:.2f},{c1[1]:.2f} {c2[0]:.2f},{c2[1]:.2f} {p_next[0]:.2f},{p_next[1]:.2f}"
        )
    segments.append("Z")
    return " ".join(segments)


def sketch_to_svg(sketch_gray: NDArray[np.uint8], cfg: VectorizeConfig | None = None) -> VectorizeResult:
    """端到端将灰度素描转换为二值线稿与带内外孔洞拓扑 (fill-rule='evenodd') 的标准 SVG 矢量图。"""
    config = cfg if cfg is not None else VectorizeConfig()
    binary = extract_binary_lineart(sketch_gray, config)
    ink_foreground = (binary == 0).astype(np.uint8) * 255

    contours, _ = cv2.findContours(ink_foreground, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    height, width = sketch_gray.shape

    subpaths: list[str] = []
    thin_paths: list[str] = []
    total_anchors = 0
    for contour in contours:
        if cv2.contourArea(contour) < 1.5 and len(contour) < 5:
            continue
        approx = cv2.approxPolyDP(contour, epsilon=config.approx_epsilon, closed=True)
        pts = np.asarray(approx, dtype=np.float64).reshape(-1, 2)
        if len(pts) < 3:
            # 单像素或双像素的线被抽稀成两个端点时，闭合填充会直接丢线。
            # 用原轮廓中心轨迹描边，不把它拼进 evenodd 的面填充路径。
            if len(pts) == 2:
                line = cv2.approxPolyDP(contour, epsilon=0.4, closed=False).reshape(-1, 2)
                thin_paths.append("M " + " L ".join(f"{x},{y}" for x, y in line))
                total_anchors += len(line)
            continue
        cmd = fit_closed_cubic_bezier_path(pts, tension=config.bezier_tension)
        if cmd:
            subpaths.append(cmd)
            total_anchors += len(pts)

    combined_d = " ".join(subpaths)
    path_element = (
        f'  <path d="{combined_d}" fill="#141414" fill-rule="evenodd" stroke="none"/>\n'
        if combined_d
        else ""
    )
    if thin_paths:
        path_element += (
            f'  <path d="{" ".join(thin_paths)}" fill="none" stroke="#141414" '
            'stroke-width="1" stroke-linecap="round" stroke-linejoin="round"/>\n'
        )
    svg_text = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}">\n'
        f'  <rect width="100%" height="100%" fill="#ffffff"/>\n'
        f"{path_element}"
        f"</svg>\n"
    )
    return VectorizeResult(
        binary_lineart=binary,
        svg_text=svg_text,
        num_subpaths=len(subpaths) + len(thin_paths),
        num_anchors=total_anchors,
    )
