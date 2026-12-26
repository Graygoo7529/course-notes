import json
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.experiment import candidates
from scripts.summarize import aggregate, validate
from src.dataset import Dataset
from src.lightgcn import adjacency, contrastive, nt_scores, propagate, rank


def test_protocol_budget_and_pairing():
    cfg = tomllib.loads(Path("configs/protocol.toml").read_text(encoding="utf-8"))
    grid = candidates(cfg)
    assert cfg["screen_seed"] not in cfg["seeds"]
    assert all(len(set(points)) == 8 for points in grid.values())
    assert all(len(set(row)) == 1 for row in grid["C"])
    for d, e in zip(grid["D"], grid["E"], strict=True):
        assert d == pytest.approx((np.mean(e[:2]),) * 2 + (np.mean(e[2:]),) * 2)


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_propagation_and_gradient(layers):
    graph = adjacency(np.array([[0, 0], [0, 1], [1, 0]]), (2, 2), "cpu").double()
    x = torch.arange(12., dtype=torch.float64).reshape(4, 3).requires_grad_()
    even, odd = propagate(graph, x, layers)
    dense = graph.to_dense()
    ref = sum(torch.linalg.matrix_power(dense, i) @ x for i in range(layers+1)) / (layers+1)
    torch.testing.assert_close(even + odd, ref)
    actual = torch.autograd.grad((even + odd).square().sum(), x)[0]
    expected = torch.autograd.grad(ref.square().sum(), x)[0]
    torch.testing.assert_close(actual, expected)


def test_negative_weighting_and_repeated_ids():
    torch.manual_seed(4)
    ue, uo, ie, io = torch.randn(4, 3, 5, dtype=torch.float64)
    ie[2], io[2] = ie[0], io[0]
    u, i = ue + uo, ie + io
    alpha = (.6, .9, 1.3, 1.4)
    forward = nt_scores(u, i, alpha[0]*io + alpha[1]*ie)
    reverse = nt_scores(i, u, alpha[2]*ue + alpha[3]*uo)
    expected = torch.zeros((3, 3), dtype=torch.float64)
    for r in range(3):
        for c in range(3):
            item = i[c] if r == c else .6*io[c] + .9*ie[c]
            expected[r, c] = (u[r] @ item) / (u[r].norm()*i[c].norm() + 1e-8)
    torch.testing.assert_close(forward, expected)
    assert not torch.isclose(forward[0, 0], forward[0, 2])
    ref = -sum((v/.2).log_softmax(1).diag().mean() for v in [forward, reverse])/2
    torch.testing.assert_close(contrastive(ue, uo, ie, io, alpha, .2), ref)


def test_rank_macro_averaging_and_seen_mask():
    scores = torch.tensor([[5., 4., 2., 3.], [4., 2., 3., 1.], [3., 2., 4., 1.]])
    seen = torch.zeros_like(scores, dtype=torch.bool)
    seen[0, 0] = True
    goals = torch.zeros_like(seen)
    goals[0, [1, 2]] = True
    goals[1, 2] = True
    d = 1 / math.log2(3)
    recall, ndcg = rank(scores, seen, goals, k=2)
    assert recall.item() == pytest.approx(.75)
    assert ndcg.item() == pytest.approx((1/(1+d)+d)/2)


def test_data_and_sampling(tmp_path):
    train = [(i % 2, i, 1) for i in range(50)]
    np.savetxt(tmp_path / "train.txt", train, fmt="%d")
    np.savetxt(tmp_path / "valid.txt", [(0, 1, 1), (0, 99, 1), (2, 1, 1)], fmt="%d")
    data = Dataset(tmp_path, "cpu")  # no test file needed to train
    assert data.stats["valid_users"] == data.stats["valid_warm"] == 1
    batches = data.epoch(np.random.default_rng(42))
    assert torch.equal(batches, data.epoch(np.random.default_rng(42)))
    u, i, neg = batches.T
    assert data.seen[u, i-2].all()
    assert not data.seen[u, neg-2].any()
    np.savetxt(tmp_path / "test.txt", [(0, 1, 1)], fmt="%d")
    with pytest.raises(ValueError, match="overlap"):
        data.targets("test")


def test_summary_rejects_incomplete_or_cross_selected_runs():
    cfg = {"seeds": [1, 2], "screen_seed": 3, "screen_epochs": 2, "epochs": 4,
           "candidates": {"C": [.7, .9], "D": [[.6, .9], [.7, .8]], "E": [[.5]*4, [.8]*4]}}
    trials = [{"group": g, "alpha": list(a), "valid_ndcg20": i/10, "epochs": 2, "seed": 3}
              for g, rows in candidates(cfg).items() for i, a in enumerate(rows)]
    chosen = {"A": None, "B": [1.]*4, **{t["group"]: t["alpha"] for t in trials}}
    selection = {"trials": trials, "selected": chosen}
    runs = [{"seed": s, "group": g, "epochs": 4, "best_epoch": 2, "alpha": a, "seconds": 4,
             "test_recall20": s/10, "test_ndcg20": (s + int(g == "E"))/10, "peak_mib": 1}
            for g, a in chosen.items() for s in [2, 1]]
    validate(cfg, selection, runs)
    summary, paired = aggregate("toy", runs)
    assert summary[-1]["ndcg20_sd"] == pytest.approx(math.sqrt(.005))
    assert [p["ndcg20"] for p in paired if p["contrast"] == "E-A"] == pytest.approx([.1, .1])
    with pytest.raises(ValueError, match="matrix"):
        validate(cfg, selection, runs[1:])
    altered = json.loads(json.dumps(selection))
    altered["selected"]["C"] = [.7]*4
    with pytest.raises(ValueError, match="argmax"):
        validate(cfg, altered, runs)
