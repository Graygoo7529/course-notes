"""已知中心线时，替换笔层和在旧图上叠线有什么区别？只使用 CPU 和合成图。"""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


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


def render(base: np.ndarray, strokes: tuple[Stroke, ...]) -> np.ndarray:
    """白为 255。每条折线取到各段的最小距离，避免在接头处重复上墨。"""
    y, x = np.indices(base.shape, dtype=np.float64) + 0.5
    image = base.astype(np.float64)
    for stroke in strokes:
        distance2 = np.full_like(x, np.inf)
        for (x0, y0), (x1, y1) in zip(stroke.points, stroke.points[1:]):
            dx, dy = x1 - x0, y1 - y0
            t = np.clip(((x - x0) * dx + (y - y0) * dy) / max(dx*dx + dy*dy, 1e-12), 0, 1)
            distance2 = np.minimum(distance2, (x - x0 - t*dx)**2 + (y - y0 - t*dy)**2)
        coverage = np.exp(-4 * np.log(2) * distance2 / stroke.width**2)
        image *= 1 - stroke.opacity * coverage
    return np.rint(image).astype(np.uint8)


def write_region(previous: np.ndarray, candidate: np.ndarray, allowed: np.ndarray,
                 protected: np.ndarray) -> np.ndarray:
    if any(a.shape != previous.shape for a in (candidate, allowed, protected)):
        raise ValueError("图像和掩膜必须在同一画布上")
    if allowed.dtype != np.bool_ or protected.dtype != np.bool_:
        raise ValueError("请先将掩膜显式转换为布尔数组")
    return np.where(allowed & ~protected, candidate, previous)


def run(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    # 人为给出穿过保护条的四条波形中心线；并未从图片识别发丝。
    base = np.full((128, 160), 247, dtype=np.uint8)
    strokes = tuple(
        Stroke(f"hair:{i}", tuple((36 + i*29 + 13*np.sin(y/13 + i*0.25), float(y))
                                  for y in range(2, 129, 2)), 8.0, 0.85)
        for i in range(4)
    )
    y, _ = np.indices(base.shape)
    allowed = (y >= 9) & (y < 119)
    protected = (y >= 58) & (y < 70)
    previous = render(base, strokes)
    edited = scale_width(strokes, 0.65)
    thin = write_region(previous, render(base, edited), allowed, protected)
    overlay = write_region(previous, render(previous, edited), allowed, protected)
    changed = thin != previous
    stats = {
        "source": "synthetic-known-paths", "width_before_px": strokes[0].width,
        "width_after_px": edited[0].width, "changed_allowed": int((changed & allowed & ~protected).sum()),
        "changed_outside": int((changed & ~allowed).sum()),
        "changed_protected": int((changed & protected).sum()),
        "lighter_replace": int((thin > previous).sum()), "lighter_overlay": int((overlay > previous).sum()),
    }
    record = {"metrics": stats, "before": list(map(asdict, strokes)), "after": list(map(asdict, edited))}
    (out / "probe.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    board = Image.new("RGB", (1008, 302), "#f6f4ef")
    draw = ImageDraw.Draw(board)
    for i, (title, a) in enumerate([("Original / 8 px", previous), ("Replace / 5.2 px", thin),
                                    ("Overlay / 5.2 px", overlay)]):
        left = 8 + i * 336
        draw.text((left, 6), title, fill="#172a37", font_size=18)
        board.paste(Image.fromarray(a).resize((320, 256), Image.Resampling.NEAREST), (left, 36))
        for edge in (58, 70):
            draw.line((left, 36 + 2*edge, left+319, 36 + 2*edge), fill="#069689")
    board.save(out / "comparison.png")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="新目录，不覆盖上一次结果")
    print(json.dumps(run(parser.parse_args().out), indent=2))
