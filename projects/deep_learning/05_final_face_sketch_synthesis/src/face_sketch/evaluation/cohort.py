"""按人物评分，过滤项只保留在分母记录中。主表和强度对照均不混入额外种子。"""

from itertools import combinations
from statistics import mean

import numpy as np
import torch

from .metrics import compute_multiseed_diversity
from .perceptual import Perceptual, fid


PAIRED = ("cnn", "unet", "gan")
STOCHASTIC = ("sd", "lora", "fusion")
ROUTES = PAIRED + STOCHASTIC


def style(gray: np.ndarray) -> np.ndarray:
    """单图风格描述：留白、暗部、梯度幅值加权的 8 桶无向直方图。"""
    if gray.dtype != np.uint8 or gray.ndim != 2:
        raise ValueError("需要单通道 uint8 灰度图")
    gy, gx = np.gradient(gray.astype(np.float64))
    hist = np.histogram(np.arctan2(gy, gx) % np.pi, bins=8, range=(0., np.pi), weights=np.hypot(gx, gy))[0]
    if hist.sum() > 0:
        hist /= hist.sum()
    return np.r_[(gray >= 235).mean(), (gray < 80).mean(), hist]


def style_gap(a: np.ndarray, b: np.ndarray) -> float:
    """留白、暗部绝对差与方向总变差等权；两者仅一方无纹理时方向差记 1。"""
    tone = np.abs(a[:2]-b[:2]).sum()
    x, y = a[2:], b[2:]
    orientation = 1. if x.any() != y.any() else np.abs(x-y).sum()/2
    return float((tone+orientation)/3)


def diversity(images: torch.Tensor, styles: list[np.ndarray], model: Perceptual) -> dict:
    """同一人物同一路线的有效种子先两两比较，再由调用方按人汇总。"""
    if len(images) != len(styles) or len(images) < 2:
        raise ValueError("至少需要两个有效种子与对应风格描述")
    pairs = list(combinations(range(len(images)), 2))
    left, right = zip(*pairs, strict=True)
    distances = model.distance(images[list(left)], images[list(right)])
    return dict(mae=compute_multiseed_diversity(list(images)), lpips=float(distances.mean()),
                style_spread=mean(style_gap(styles[i], styles[j]) for i, j in pairs))


def summarize(ids: list[str], routes: tuple[str, ...], rows: list[dict],
              features: dict[tuple[str, str], np.ndarray]) -> dict:
    """每个 FID 只配对同一批人物的画师稿，不能从逐人指标拼出 FID。"""
    index = {(r["id"], r["route"]): r for r in rows}
    if len(index) != len(rows) or len(set(ids)) != len(ids):
        raise ValueError("主表重复人物或人物路线对")
    common = [i for i in ids if all((i, name) in index for name in routes)]

    def report(name: str, people: list[str]) -> dict:
        records = [index[i, name] for i in people]
        stats = {key: mean(row[key] for row in records) if records else None
                 for key in ("mae", "ssim", "lpips", "white", "dark", "style_gap")}
        finite = [r["psnr"] for r in records if not r["identical"]]
        stats.update(psnr=mean(finite) if finite else None, identical=len(records)-len(finite))
        score = None
        if len(people) >= 2:
            score = fid(np.stack([features[i, "artist"] for i in people]),
                        np.stack([features[i, name] for i in people]))
        return {"n": len(people), **stats, "fid": score}

    return {"common_ids": common, "common": {name: report(name, common) for name in routes},
            "available": {name: report(name, [i for i in ids if (i, name) in index]) for name in routes}}


def spread_summary(values: list[dict], ids: list[str], seeds: list[int]) -> dict:
    """同时报告各路 ≥2 个种子的可用集和三路所有种子齐全的严格交集。"""
    full = {name: {r["id"] for r in values if r["route"] == name and r["seeds"] == seeds}
            for name in STOCHASTIC}
    common = [i for i in ids if all(i in group for group in full.values())]

    def average(rows: list[dict]) -> dict:
        return {"n": len(rows), **{k: mean(r[k] for r in rows) if rows else None
                                   for k in ("mae", "lpips", "style_spread")}}

    result: dict = {"common_ids": common}
    for name in STOCHASTIC:
        rows = [r for r in values if r["route"] == name and len(r["seeds"]) >= 2]
        result[name] = {"available": average(rows), "common": average([r for r in rows if r["id"] in common])}
    return result


def paired_effects(rows: list[dict], ids: list[str], *, control: bool) -> dict:
    """同一批人按配对差做描述性重采样；不对每个生成种子单独抽样。"""
    if not ids:
        return {}
    index = {(r["id"], r["route"]): r for r in rows}
    comparisons = [("gan", "unet"), ("lora", "sd"), ("fusion", "gan")]
    if control:
        comparisons.extend([("fusion_equal", "lora"), ("fusion_equal", "fusion")])
    rng = np.random.default_rng(2026)
    draws = rng.integers(len(ids), size=(10000, len(ids)))
    result = {}
    for a, b in comparisons:
        effects = {}
        for metric in ("ssim", "lpips"):
            delta = np.array([index[i, a][metric]-index[i, b][metric] for i in ids])
            bounds = np.percentile(delta[draws].mean(1), [2.5, 97.5])
            wins = delta > 0 if metric == "ssim" else delta < 0
            effects[metric] = dict(mean=float(delta.mean()), wins=int(wins.sum()), interval=bounds.tolist())
        result[f"{a}-{b}"] = effects
    return result
