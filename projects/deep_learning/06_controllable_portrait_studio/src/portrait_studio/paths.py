"""M5 研究：按端点和切向拼接已拟合短线。不移动原端点，不重新估计底色。"""

import math

import numpy as np

from .drawing import Stroke


def connections(lines: tuple[Stroke, ...], *, tangent: bool) -> list[tuple[int, int]]:
    """端点编号 2i、2i+1 属于第 i 根短线；每个端点至多匹配一次，禁止闭环。"""
    if not lines:
        return []
    if any(len(s.points) != 2 or s.points[0] == s.points[1] for s in lines):
        raise ValueError("端点匹配仅接受非退化的直线")
    ends = np.array([s.points for s in lines], dtype=float).reshape(-1, 2)
    outward = ends - ends[np.arange(len(ends)) ^ 1]
    outward /= np.linalg.norm(outward, axis=1, keepdims=True).clip(min=1e-8)
    a, b = np.triu_indices(len(ends), k=1)
    gaps = ends[b] - ends[a]
    distance = np.linalg.norm(gaps, axis=1)
    ok = (a//2 != b//2) & (distance <= 3.5)
    cost = distance.copy()
    if tangent:
        alignment = -(outward[a]*outward[b]).sum(1)
        direction = gaps / distance.clip(min=1e-8)[:, None]
        facing = np.minimum((outward[a]*direction).sum(1), -(outward[b]*direction).sum(1))
        widths = np.repeat([s.width for s in lines], 2)
        opacity = np.repeat([s.opacity for s in lines], 2)
        dw = np.abs(np.log(widths[a]/widths[b]))
        da = np.abs(opacity[a]-opacity[b])
        ok &= (alignment >= 0.9) & ((distance < 0.5) | (facing >= 0.6)) & (dw < 0.5) & (da < 0.3)
        cost += 4*(1-alignment) + dw + 2*da
    candidates = np.flatnonzero(ok)
    groups = np.arange(len(lines))
    used = set()
    links = []
    for k in candidates[np.argsort(cost[candidates], kind="stable")]:
        i, j = int(a[k]), int(b[k])
        left, right = groups[i//2], groups[j//2]
        if i in used or j in used or left == right:
            continue
        groups[groups == right] = left
        used.update((i, j))
        links.append((i, j))
    return links


def _chains(lines: tuple[Stroke, ...], links: list[tuple[int, int]]) -> list[list[Stroke]]:
    """从自由端出发，按链方向排列各段，保留各自的几何和材质。"""
    peers = {i: j for a, b in links for i, j in ((a, b), (b, a))}
    if len(peers) != 2*len(links) or any(not 0 <= i < 2*len(lines) for i in peers):
        raise ValueError("重复或越界的端点")
    visited = set()
    chains = []
    for start in range(2*len(lines)):
        if start in peers or start//2 in visited:
            continue
        current = start
        chain = []
        while True:
            index = current//2
            visited.add(index)
            line = lines[index]
            if len(line.points) != 2 or line.points[0] == line.points[1]:
                raise ValueError("路径合并仅接受非退化的直线")
            chain.append(line if current % 2 == 0 else
                         Stroke(line.id, line.points[::-1], line.width, line.opacity))
            if (current ^ 1) not in peers:
                break
            current = peers[current ^ 1]
        chains.append(chain)
    if len(visited) != len(lines):
        raise ValueError("不接受环形链")
    return chains


def join(lines: tuple[Stroke, ...], links: list[tuple[int, int]]) -> tuple[Stroke, ...]:
    """旧对照：单条折线只有一组笔宽与墨量，按原段长度加权。"""
    paths = []
    for chain in _chains(lines, links):
        if len(chain) == 1:
            paths.append(chain[0])
            continue
        weights = [math.dist(*s.points) for s in chain]
        width = sum(s.width*w for s, w in zip(chain, weights, strict=True))/sum(weights)
        opacity = sum(s.opacity*w for s, w in zip(chain, weights, strict=True))/sum(weights)
        paths.append(Stroke("+".join(s.id for s in chain), tuple(p for s in chain for p in s.points),
                            width, opacity))
    return tuple(paths)


def render_profiles(paper: np.ndarray, lines: tuple[Stroke, ...], links: list[tuple[int, int]],
                    factors: tuple[float, ...], *, preserve_overlap: bool) -> np.ndarray:
    """灰度实验画笔：原段保持参数，桥段沿投影插值。所有倍率共用配对，不再选笔。"""
    if paper.ndim != 2 or not factors or any(k <= 0 or not math.isfinite(k) for k in factors):
        raise ValueError("需要灰度底色与有限正倍率")
    scale = np.array(factors, dtype=float)[:, None, None]
    images = np.broadcast_to(paper, (len(factors), *paper.shape)).astype(float)
    for chain in _chains(lines, links):
        endpoints = np.array([p for line in chain for p in line.points])
        pad = 4*max(factors)*max(line.width for line in chain)
        left, top = np.maximum(0, np.floor(endpoints.min(0)-pad).astype(int))
        right, bottom = np.minimum(paper.shape[::-1], np.ceil(endpoints.max(0)+pad).astype(int))
        if left >= right or top >= bottom:
            continue
        image = images[:, top:bottom, left:right]
        x = np.arange(left, right)+0.5
        y = np.arange(top, bottom)[:, None]+0.5
        opacity = np.zeros_like(image)
        transmission = np.ones_like(image)
        for i, ((x0, y0), (x1, y1)) in enumerate(zip(endpoints[:-1], endpoints[1:], strict=True)):
            dx, dy = x1-x0, y1-y0
            t = np.clip(((x-x0)*dx+(y-y0)*dy)/max(dx*dx+dy*dy, 1e-12), 0, 1)
            distance2 = (x-x0-t*dx)**2 + (y-y0-t*dy)**2
            a, b = chain[i//2], chain[(i+1)//2]
            w = a.width+t*(b.width-a.width)
            ink = (a.opacity+t*(b.opacity-a.opacity))*np.exp(-4*np.log(2)*distance2/(w*scale)**2)
            # 链内按最大覆盖率上一次墨；额外保留原段本来就存在的叠墨，桥段不重复加深。
            np.maximum(opacity, ink, out=opacity)
            if preserve_overlap and i % 2 == 0:
                transmission *= 1-ink
        image *= np.minimum(1-opacity, transmission) if preserve_overlap else 1-opacity
    return np.rint(images).astype(np.uint8)
