"""E7：锁定 G2 权重，交叉比较两种语言表示与两种读出训练集，逐句保留最近目标。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from portrait_studio.stroke_io import verify
from portrait_studio.structure import StructureNet
if __package__:
    from .plan_structure import CHALLENGE, REVISION, contrasts
    from .structure_text import FRESH, NEGATIVE, SEEN, STUDY, TRAIN, encode
    from .train_structure import expand_controls, fit_readout, goals, load_maps, metrics, predict, readout
else:
    from plan_structure import CHALLENGE, REVISION, contrasts
    from structure_text import FRESH, NEGATIVE, SEEN, STUDY, TRAIN, encode
    from train_structure import expand_controls, fit_readout, goals, load_maps, metrics, predict, readout


@torch.inference_mode()
def run(data: Path, net: Path, probe: Path, out: Path, models: Path, device: str) -> None:
    info = json.loads((net/"run.json").read_bytes())
    report = json.loads((probe/"probe.json").read_bytes())
    rows = [TRAIN[0], *FRESH, *NEGATIVE, CHALLENGE]
    prompts = [s for row in rows for s in row]
    if (report["revision"] != REVISION or report["prompts"] != prompts or not info["factorized"]
            or info["encoder"] != "bge" or info["classes"] != list(STUDY)):
        raise ValueError("需要 BGE 三因子训练与对应 Qwen 读出记录")
    verify(data/"data.json", info["data_sha256"])
    _, _, val, truth = load_maps(data, device)
    train = contrasts()
    x = torch.tensor(encode(models, "bge", [s for s, _ in train]+prompts, device))
    y = torch.tensor(goals())
    vectors = {}
    for key, n in (("original", len(TRAIN)*len(SEEN)), ("contrast", len(train))):
        params = fit_readout(x[:n], y[[k for _, k in train[:n]]])
        vectors[f"bge-{n}"] = readout(params, x[len(train):])
        probe_run = report["runs"][key]
        if probe_run["train"] != n:
            raise ValueError("读出层样本数不同")
        vectors[f"qwen-{n}"] = torch.tensor(probe_run["factors"])
    groups = {"canonical": [0], "fresh": [1, 2], "negation": [3, 4], "challenge": [5]}
    model = StructureNet().to(device).eval()
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for name, factors in vectors.items():
        nearest = []
        for seed in info["seeds"]:
            rec = next(r for r in info["runs"] if r["mode"] == "G2" and r["seed"] == seed)
            path = net/f"G2-{seed}.pt"
            verify(path, rec["sha256"])
            model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
            codes = expand_controls(factors).to(device).split(len(STUDY))
            nearest.append(torch.stack([metrics(predict(model, val, c), truth)["nearest"] for c in codes]))
        ids = torch.stack(nearest)
        hit = (ids == torch.arange(len(STUDY), device=device)).float()
        means = {k: hit[:, indices][:, :, :, SEEN].mean().item() for k, indices in groups.items()}
        print(name, means, "negated straight", int(hit[:, 3, :, 0].sum()))
        results[name] = dict(means=means, factors=factors.tolist(), nearest=ids.tolist())
    summary = dict(seeds=info["seeds"], classes=list(STUDY), sentences=rows, groups=groups,
                   net_sha256=sha256((net/"run.json").read_bytes()).hexdigest(), results=results)
    (out/"comparison.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False), "utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "net", "probe", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--models", type=Path, default=Path("checkpoints"))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    run(**vars(cli.parse_args()))
