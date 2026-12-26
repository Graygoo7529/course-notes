"""E1 only: fixed ML-1M coefficients from upstream/run.sh, never added to the search."""

from pathlib import Path

import torch

from scripts.experiment import evaluate, fit, write_json
from scripts.prepare import ROOT
from scripts.summarize import load_json, write_csv
from src.dataset import Dataset


def script_alpha() -> tuple[float, ...]:
    text = (ROOT / "upstream/run.sh").read_text(encoding="utf-8")
    cli = dict(line.split("=") for line in text.splitlines() if line.startswith("alpha_"))
    # First argument weights candidate ODD layers, second weights EVEN layers.
    # For candidate users the user source is EVEN; hence alpha_ui goes third.
    return tuple(float(cli[key]) for key in ("alpha_iu", "alpha_ii", "alpha_ui", "alpha_uu"))


def main() -> None:
    root = Path("outputs/main")
    cfg = load_json(root / "manifest.json")["config"]
    alpha = script_alpha()
    folder = root / "ml-1m/fixed-run-sh"
    folder.mkdir(parents=True, exist_ok=True)
    protocol = {"source": "upstream/run.sh", "alpha": list(alpha), "config": cfg}
    record = folder / "protocol.json"
    if record.exists() and load_json(record) != protocol:
        raise ValueError("fixed reference has changed")
    write_json(record, protocol)
    data = Dataset(Path("data/ml-1m"), "cuda")
    runs = [fit(data, cfg, folder / str(seed), seed, alpha, screen=False) for seed in cfg["seeds"]]
    test = data.targets("test")
    for run in runs:
        x = torch.load(folder / str(run["seed"]) / "initial.pt", weights_only=True, map_location="cuda")
        if abs(evaluate(data, x, cfg["layers"], data.valid)[1] - run["valid_ndcg20"]) > 1e-6:
            raise ValueError("reference checkpoint failed replay")
        recall, ndcg = evaluate(data, x, cfg["layers"], test)
        run.update(alpha=list(alpha), test_recall20=recall, test_ndcg20=ndcg)
    write_json(folder / "results.json", {"stats": data.stats, "runs": runs})
    Path("results").mkdir(exist_ok=True)
    write_csv(Path("results/ml-1m-fixed-run-sh.csv"), runs)


if __name__ == "__main__":
    main()
