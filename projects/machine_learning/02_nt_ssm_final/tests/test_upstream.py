"""Integration: do not manually reconstruct the two calls inside LightGCN_NT.train."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.reference import script_alpha
from src.lightgcn import contrastive


@pytest.mark.skipif(not Path("upstream/run.sh").exists(), reason="run scripts.prepare first")
def test_run_sh_mapping(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("upstream").resolve()))
    upstream = importlib.import_module("model.graph.LightGCN_NT")
    assert script_alpha() == (1., .8, .8, 1.2)
    # Intercept immediately after the original optimizer's first Adam step. Only
    # supply a fixed batch and encoder; leave both argument lists in train() intact.
    torch.manual_seed(3)
    table = torch.randn(4, 3, 5)

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(table.clone())
            self.embedding_dict = {"user_emb": self.table[0], "item_emb": self.table[2]}

        def cuda(self, *args, **kwargs):
            return self

        def forward(self):
            return self.table.unbind(0)

    model = Encoder()
    uid, iid = [0, 2, 1], [0, 1, 2]
    monkeypatch.setattr(upstream, "next_batch_pairwise", lambda *_: [(uid, iid, [2, 0, 1])])

    class StopAfterStep(Exception):
        pass

    def stop(*args):
        raise StopAfterStep

    config = SimpleNamespace(
        model=model, data=None, maxEpoch=1, loss_type="ssm", reg=0., batch_size=3,
        alpha_iu=.6, alpha_ii=.9, alpha_ui=1.1, alpha_uu=1.4, lRate=.001, tau=.2,
        ssm_loss=upstream.LightGCN_NT.ssm_loss.__get__(model), test=stop, evaluate=stop,
    )
    with pytest.raises(StopAfterStep):
        upstream.LightGCN_NT.train(config)
    ue, uo, ie, io = table.requires_grad_().unbind(0)
    expected = contrastive(ue[uid], uo[uid], ie[iid], io[iid], (.6, .9, 1.1, 1.4), .2)
    expected.backward()
    torch.testing.assert_close(model.table.grad, table.grad, atol=2e-6, rtol=0)
