"""Execute the author's encoders and loss functions alongside our training path."""

import json
import math
import sys
from pathlib import Path
from importlib import import_module

import numpy as np
import torch
from torch.nn import functional as F

from scripts.prepare import ROOT, REVISION
from src.lightgcn import adjacency, contrastive, nt_scores, objective, propagate, rank


def verify() -> dict:
    sys.path.insert(0, str(ROOT / "upstream"))
    base = import_module("model.graph.LightGCN")
    nt = import_module("model.graph.LightGCN_NT")
    Interaction = import_module("data.ui_graph").Interaction
    Metric = import_module("util.evaluation").Metric
    errors = {}

    def check(name, actual, expected, tol=2e-6):
        err = float((actual - expected).abs().max().detach())
        if not err <= tol:
            raise AssertionError(f"{name}: {err} > {tol}")
        errors[name] = {"max_abs": err, "tolerance": tol}

    # 小明、小红、小李、小张。首次出现的物品 ID 顺序与上游连续编号相同。
    edges = np.array([
        [0, 0], [0, 1], [1, 0], [1, 1], [1, 2],
        [2, 3], [2, 4], [3, 0], [3, 2], [3, 4],
    ])
    data = Interaction(None, [(u, i, 1) for u, i in edges], [], [])
    g = adjacency(edges, (4, 5), "cuda")
    dense = torch.zeros((9, 9), device="cuda", dtype=torch.float64)
    for u, i in edges:
        dense[u, 4 + i] = dense[4 + i, u] = 1
    deg = dense.sum(1).rsqrt()
    dense = deg[:, None] * dense * deg[None, :]
    check("normalized_adjacency", g.to_dense(), dense)
    torch.manual_seed(2026)
    x = torch.randn((9, 6), device="cuda", requires_grad=True)
    layers = 2
    reference = sum(torch.linalg.matrix_power(dense, k) for k in range(layers + 1)) / (layers + 1)
    even, odd = propagate(g, x, layers)
    check("matrix_powers", even + odd, reference @ x.double())

    original = base.LGCN_Encoder(data, 6, layers).cuda()
    typed = nt.LGCN_Encoder(data, 6, layers).cuda()
    with torch.no_grad():
        for encoder in (original, typed):
            encoder.embedding_dict["user_emb"].copy_(x[:4])
            encoder.embedding_dict["item_emb"].copy_(x[4:])
    u, i = original()
    ue, uo, ie, io = typed()
    check("upstream_parity", torch.cat((ue + uo, ie + io)), torch.cat((u, i)))
    check("csr_vs_upstream_even", even, torch.cat((ue, ie)))
    check("csr_vs_upstream_odd", odd, torch.cat((uo, io)))
    check("all_neighbor_pairs", u @ i.T, reference[:4] @ (x.double() @ x.double().T) @ reference[4:].T)
    parts = ue @ io.T + uo @ ie.T + ue @ ie.T + uo @ io.T
    check("four_terms", parts, u @ i.T)
    den = u.norm(dim=1)[:, None] * i.norm(dim=1)[None, :] + 1e-8
    check("four_cosines", parts / den, F.normalize(u) @ F.normalize(i).T)

    # 重复用户与物品都保留；非对角线仍为竞争项。最后一列为未交互的负物品。
    batch = torch.tensor([[0, 4, 6], [1, 6, 8], [2, 7, 4], [3, 4, 5], [0, 5, 8]], device="cuda")
    uid, iid, neg = batch.T
    iid = iid - 4
    a, b, c, d = ue[uid], uo[uid], ie[iid], io[iid]
    ssm = base.LightGCN.ssm_loss(None, u[uid], i[iid], 0.2)
    one = nt.LightGCN_NT.ssm_loss(None, a, b, c, d, 1., 1., 0.2)
    check("ones_one_direction", one, ssm)
    check("baseline", contrastive(a, b, c, d, None, .2), ssm)
    alpha = (.65, 1.15, .85, 1.35)
    # 上游的第一个系数总是乘候选奇层，反向时即用户的物品来源（第四项）。
    left = nt.LightGCN_NT.ssm_loss(None, a, b, c, d, alpha[0], alpha[1], .2)
    right = nt.LightGCN_NT.ssm_loss(None, c, d, a, b, alpha[3], alpha[2], .2)
    check("bidirectional", contrastive(a, b, c, d, alpha, .2), (left + right) / 2)
    check("positive_diagonal", nt_scores(a+b, c+d, .65*d + 1.15*c).diag(),
          F.cosine_similarity(a+b, c+d))
    for tag, encoder, loss, weights in [
        ("A", original, ssm, None), ("E", typed, (left + right) / 2, alpha)
    ]:
        emb = encoder.embedding_dict
        actual = objective(g, x, batch, weights, 2, .2, 1e-4, 8)
        expected = loss + base.l2_reg_loss(
            1e-4, emb["user_emb"][uid], emb["item_emb"][iid], emb["item_emb"][neg-4]
        ) / 8
        check(f"{tag}_loss_with_regularization", actual, expected)
        grad = torch.autograd.grad(actual, x)[0]
        expected_grad = torch.autograd.grad(expected, (emb["user_emb"], emb["item_emb"]))
        check(f"{tag}_embedding_gradient", grad, torch.cat(expected_grad))

    # 直接在初始参数上做中心差分，不冻结余弦分母。
    xd = x.detach().double().requires_grad_()
    gd = g.double()

    def fn(z):
        return objective(gd, z, batch, alpha, 2, .2, 1e-4, 8)

    dx = torch.autograd.grad(fn(xd), xd)[0]
    numerical = torch.empty_like(dx)
    h = 1e-5
    with torch.no_grad():
        for p in range(xd.numel()):
            step = torch.zeros_like(xd)
            step.view(-1)[p] = h
            numerical.view(-1)[p] = (fn(xd + step) - fn(xd - step)) / (2*h)
    check("finite_difference_54", dx, numerical, 1e-7)

    # 训练项得分最高但要屏蔽。前 3 名命中位置 1、3；第二个用户没有有效目标。
    scores = torch.tensor([[9., 7., 8., 6., 5.], [1., 2., 3., 4., 5.]])
    seen = torch.zeros_like(scores, dtype=torch.bool)
    seen[0, 0] = True
    targets = torch.zeros_like(seen)
    targets[0, [2, 3, 4]] = True
    gold = torch.tensor([2/3, 1.5 / (1.5 + 1/math.log2(3))], dtype=torch.float64)
    check("masked_ranking", rank(scores, seen, targets, k=3), gold, 1e-12)
    origin = {0: {2: 1, 3: 1, 4: 1}}
    rec = {0: [(2, 8), (1, 7), (3, 6)]}
    metrics = [Metric.recall(Metric.hits(origin, rec), origin), Metric.NDCG(origin, rec, 3)]
    check("official_rounded_ranking", torch.tensor(metrics), gold, 5.1e-6)
    return {
        "revision": REVISION, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "checks": errors,
    }


if __name__ == "__main__":
    result = json.dumps(verify(), indent=2)
    print(result)
    Path("results").mkdir(exist_ok=True)
    Path("results/e0.json").write_text(result + "\n", encoding="utf-8")
