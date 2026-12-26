"""LightGCN + A–E: full-batch propagation, in-batch candidates, full-catalog ranking."""

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def adjacency(train: np.ndarray, shape: tuple[int, int], device: str) -> Tensor:
    """Symmetric D^(-1/2) A D^(-1/2), without self-loops. Only train edges enter."""
    from scipy.sparse import csr_matrix

    users, items = train.T
    items = items + shape[0]
    row = np.concatenate((users, items))
    col = np.concatenate((items, users))
    inv = np.bincount(row, minlength=sum(shape)).astype(np.float32) ** -0.5
    mat = csr_matrix((inv[row] * inv[col], (row, col)), shape=(sum(shape), sum(shape)))
    return torch.sparse_csr_tensor(
        torch.from_numpy(mat.indptr), torch.from_numpy(mat.indices), torch.from_numpy(mat.data),
        size=mat.shape, device=device,
    )


class _Propagate(torch.autograd.Function):
    """The fixed graph is symmetric, so backward can reuse CSR instead of transposing."""

    @staticmethod
    def forward(ctx, graph: Tensor, x: Tensor) -> Tensor:
        ctx.save_for_backward(graph)
        return torch.sparse.mm(graph, x)

    @staticmethod
    def backward(ctx, *grad_outputs: Tensor):
        (graph,) = ctx.saved_tensors
        (grad,) = grad_outputs
        return None, torch.sparse.mm(graph, grad.contiguous())


def propagate(graph: Tensor, x: Tensor, layers: int) -> tuple[Tensor, Tensor]:
    # 偶数层保留同类来源，奇数层聚合异类来源。两者都除以总层数（含第 0 层）。
    even, odd = x, torch.zeros_like(x)
    for layer in range(1, layers + 1):
        x = _Propagate.apply(graph, x)
        if layer % 2:
            odd = odd + x
        else:
            even = even + x
    return even / (layers + 1), odd / (layers + 1)


def initial(shape: tuple[int, int], dim: int, device: str) -> nn.Parameter:
    # Official encoder initializes the two ID tables separately on CPU.
    tables = [nn.init.xavier_uniform_(torch.empty(n, dim)) for n in shape]
    return nn.Parameter(torch.cat(tables).to(device))


def nt_scores(anchor: Tensor, candidate: Tensor, weighted: Tensor) -> Tensor:
    # 将四次内积合并成一次：只给候选侧的两个来源加权。分母永远用完整向量。
    den = anchor.norm(dim=1)[:, None] * candidate.norm(dim=1)[None, :] + 1e-8
    numerator = anchor @ weighted.T
    # 即使同一 ID 重复出现，也只把对角线当作正例，与官方实现一致。
    numerator.diagonal().copy_((anchor * candidate).sum(dim=1))
    return numerator / den


def contrastive(
    ue: Tensor, uo: Tensor, ie: Tensor, io: Tensor, alpha: tuple[float, ...] | None, tau: float
) -> Tensor:
    """alpha in paper order (I←U, I←I, U←U, U←I); None = single direction SSM."""
    u, i = ue + uo, ie + io
    labels = torch.arange(len(u), device=u.device)
    if alpha is None:
        scores = F.normalize(u, dim=1) @ F.normalize(i, dim=1).T
        return F.cross_entropy(scores / tau, labels)
    iu, ii, uu, ui = alpha
    forward = nt_scores(u, i, iu * io + ii * ie)
    reverse = nt_scores(i, u, uu * ue + ui * uo)
    return (F.cross_entropy(forward / tau, labels) + F.cross_entropy(reverse / tau, labels)) / 2


def objective(
    graph: Tensor, x: Tensor, batch: Tensor, alpha: tuple[float, ...] | None,
    layers: int, tau: float, reg: float, batch_size: int,
) -> Tensor:
    # 物品列预先加上用户数偏移。第三列的随机负物品只参加原实现的正则项。
    users, items, negatives = batch.unbind(1)
    even, odd = propagate(graph, x, layers)
    loss = contrastive(even[users], odd[users], even[items], odd[items], alpha, tau)
    penalty = x[users].norm() + x[items].norm() + x[negatives].norm()
    return loss + reg * penalty / (len(batch) * batch_size)


@torch.no_grad()
def rank(scores: Tensor, seen: Tensor, relevant: Tensor, k: int = 20) -> Tensor:
    """Macro Recall and binary NDCG over users with at least one warm target."""
    top = scores.masked_fill(seen, -torch.inf).topk(k, dim=1).indices
    hits = relevant.gather(1, top)
    counts = relevant.sum(dim=1)
    weights = torch.arange(2, k + 2, device=scores.device, dtype=torch.float64).log2().reciprocal()
    ideal = weights.cumsum(0)[counts.clamp(1, k) - 1]
    recall = hits.sum(dim=1).double() / counts.clamp(min=1)
    ndcg = (hits * weights).sum(dim=1) / ideal
    # 零目标用户既不进分子，也不进宏平均分母。
    return torch.stack((recall.sum(), ndcg.sum())) / (counts > 0).sum()
