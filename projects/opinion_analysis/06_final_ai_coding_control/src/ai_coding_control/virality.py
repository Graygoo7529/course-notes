"""传播树几何指标计算：第一层直接互动占比、最大深度与结构病毒性（树上任意两节点平均步数距离）。"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class TreeGeometry:
    """单棵传播/讨论树的几何形态摘要。"""

    node_count: int
    max_depth: int
    first_layer_share: float
    structural_virality: float


def compute_tree_geometry(root_id: str, parent_child_edges: Iterable[tuple[str, str]]) -> TreeGeometry:
    """在线性时间 O(N) 内精确计算有根传播树的首层占比、最大深度与结构病毒性 D。

    利用树上每条边两侧子树规模 s_v 与 (N - s_v) 的乘积求和：
        sum_{u < v} d(u, v) = sum_{v != root} s_v * (N - s_v)
    从而避免 O(N^2) 全源最短路遍历。
    """
    children: dict[str, list[str]] = defaultdict(list)
    seen_children: set[str] = {root_id}
    for parent, child in parent_child_edges:
        if child in seen_children:
            continue
        seen_children.add(child)
        children[parent].append(child)

    order: list[str] = []
    depth: dict[str, int] = {root_id: 0}
    queue: deque[str] = deque([root_id])
    while queue:
        u = queue.popleft()
        order.append(u)
        for v in children.get(u, ()):
            depth[v] = depth[u] + 1
            queue.append(v)

    n = len(order)
    if n <= 1:
        return TreeGeometry(node_count=n, max_depth=0, first_layer_share=0.0, structural_virality=0.0)

    first_layer_count = sum(1 for u in order if depth[u] == 1)
    first_layer_share = first_layer_count / (n - 1)
    max_depth = max(depth.values())

    subtree_size: dict[str, int] = {u: 1 for u in order}
    for u in reversed(order):
        for v in children.get(u, ()):
            subtree_size[u] += subtree_size[v]

    dist_sum = sum(subtree_size[u] * (n - subtree_size[u]) for u in order if u != root_id)
    virality = (2.0 * dist_sum) / (n * (n - 1))
    return TreeGeometry(
        node_count=n,
        max_depth=max_depth,
        first_layer_share=first_layer_share,
        structural_virality=virality,
    )
