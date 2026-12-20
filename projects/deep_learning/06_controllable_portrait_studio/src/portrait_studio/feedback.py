"""只在本机测量当前画稿；量化颜色及局部候选的变化，不代替用户评判氛围。"""

import numpy as np
from PIL import Image

from .art import color_pair
from .commands import compile_request
from .planning import Refusal
from .studio import Studio


def colors(rgb: np.ndarray, mask: np.ndarray) -> dict | None:
    """用统一的色相窗观察换色残留，忽略低色度像素；分母包括选区中的纸白。"""
    if not mask.any():
        return None
    pixels = rgb[mask]
    hue = np.asarray(Image.fromarray(rgb).convert("HSV"))[:, :, 0][mask].astype(float)*360/255
    span = np.ptp(pixels, axis=1)
    chromatic = span >= 12
    purple = chromatic & (hue >= 255) & (hue < 300)
    return {
        "area": len(pixels), "chroma": float(span.mean()), "purple_pixels": int(purple.sum()),
        "white_pct": float((pixels.min(axis=1) >= 235).mean()*100),
        "purple_pct": float(purple.mean()*100),
        "green_pct": float((chromatic & (hue >= 90) & (hue < 180)).mean()*100),
    }


def palette_hints(rgb: np.ndarray, area: np.ndarray, palette: str) -> dict:
    """比较可写背景与两种颜料的色相。邻域可重叠，低色度像素不强行归类。"""
    pigments = np.asarray([color_pair(palette)], dtype=np.uint8)
    targets = np.asarray(Image.fromarray(pigments).convert("HSV"))[0, :, 0].astype(float)
    hue = np.asarray(Image.fromarray(rgb).convert("HSV"))[:, :, 0][area].astype(float)
    chromatic = np.ptp(rgb[area], axis=1) >= 12
    hints = {}
    for name, target in zip(palette.split("配"), targets, strict=True):
        distance = np.abs(hue-target)
        near = chromatic & (np.minimum(distance, 255-distance) <= 15*255/360)
        hints[name] = int(near.sum())
    return hints


def feedback(studio: Studio, base: int) -> dict:
    """检查已确认图，而不是暂存预览。每个气泡都从同一版本只读试画。"""
    state = studio.status()
    if type(base) is not int or base != state["current"]:
        raise Refusal("stale_revision", "作品版本已改变，请重新检查")
    canvas = studio.canvas
    image = studio.current_image()
    whole = colors(image, np.ones(image.shape[:2], dtype=bool))
    bg = canvas.background
    area = bg & ~canvas.lock if bg is not None else np.zeros_like(canvas.lock)
    stats = colors(image, area)
    notes, suggestions = [], []
    direction = canvas.source.get("direction") or {}
    palette = direction.get("palette")
    hints = {}
    if stats is not None:
        notes.append(f"可写背景中近白 {stats['white_pct']:.1f}%，平均色差跨度 {stats['chroma']:.1f}。")
        if palette and "配" in palette:
            hints = palette_hints(image, area, palette)
            notes.append("背景中接近色板的像素数：" + "、".join(f"{name} {n}" for name, n in hints.items())
                         + "。低色度不计，两个范围可能重叠。")
        if studio.eyes_protected():
            # 建议只改已经授权的背景，不把“再画一稿”包装成局部保护。
            options = {}
            if palette and ("松绿" in palette or "薄荷" in palette):
                options.update({"背景轻染薄荷绿": "green_pct", "背景换成薄荷绿": "green_pct"})
            if direction.get("paper") != "full":
                options["背景留白"] = "white_pct"
            if state["versions"][base].get("background", "reset") != "reset":
                options["恢复原背景"] = None
            for option, metric in options.items():
                text = option+"，人物不动，眼睛不要动"
                try:
                    trial, pixels = studio.trial(compile_request(text, base))
                except Refusal:
                    continue
                measured = colors(pixels, area)
                assert measured is not None
                if metric and measured[metric] <= stats[metric]:
                    continue
                delta = measured["chroma"]-stats["chroma"]
                suggestions.append({"text": text, "base": base, "checks": trial["checks"],
                                    "after": measured, "chroma_delta": delta,
                                    "caution": "颜色更浓，请核对淡彩要求" if direction.get("chroma") == "muted"
                                    and delta > 0 else None})
    else:
        notes.append("没有可核对的背景选区，不对整图代算。")
    assert whole is not None
    notes.append("请人工核对发际、肤色和氛围。局部建议可能改变原配色和浓淡，试画不自动提交。")
    return {"current": base, "background": stats, "whole": whole, "palette_pixels": hints,
            "notes": notes, "suggestions": suggestions}
