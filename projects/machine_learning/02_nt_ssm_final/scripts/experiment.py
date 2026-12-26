"""Run the predeclared E1/E2 protocol. Resume only fully completed trials."""

import argparse
import csv
import hashlib
import json
import random
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

from scripts.prepare import REVISION
from src.dataset import Dataset
from src.lightgcn import initial, objective, propagate, rank


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def candidates(cfg: dict) -> dict[str, list[tuple[float, ...]]]:
    sets = cfg["candidates"]
    result: dict[str, list[tuple[float, ...]]] = {
        "C": [(a,) * 4 for a in sets["C"]],
        "D": [(a, a, b, b) for a, b in sets["D"]],
        "E": [tuple(row) for row in sets["E"]],
    }
    if len({len(v) for v in result.values()}) != 1:
        raise ValueError("mismatched screening budgets")
    return result


@torch.no_grad()
def evaluate(data: Dataset, x: torch.Tensor, layers: int, target: torch.Tensor) -> tuple[float, float]:
    even, odd = propagate(data.graph, x, layers)
    users, items = (even + odd).split(data.shape)
    recall, ndcg = rank(users @ items.T, data.seen, target).tolist()
    return recall, ndcg


def fit(
    data: Dataset, cfg: dict, folder: Path, seed: int, alpha: tuple[float, ...] | None,
    *, screen: bool,
) -> dict:
    if (folder / "done.json").exists():
        return json.loads((folder / "done.json").read_text())
    folder.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    x = initial(data.shape, cfg["dim"], data.device)
    optimizer = torch.optim.Adam([x], lr=cfg["lr"])
    best, best_epoch = -1., 0
    best_x = None
    batch_size = cfg["batch_size"]
    epochs = cfg["screen_epochs" if screen else "epochs"]
    start = time.perf_counter()
    with (folder / "curve.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "loss", "valid_recall20", "valid_ndcg20", "train_s", "eval_s"])
        for epoch in range(1, epochs + 1):
            t = time.perf_counter()
            total = torch.zeros((), device=data.device)
            for batch in data.epoch(rng).split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = objective(
                    data.graph, x, batch, alpha, cfg["layers"], cfg["tau"], cfg["reg"], batch_size
                )
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(batch)
            epoch_loss = total.item() / len(data.train)
            train_s = time.perf_counter() - t
            recall, ndcg = evaluate(data, x, cfg["layers"], data.valid)
            eval_s = time.perf_counter() - t - train_s
            if not np.isfinite([epoch_loss, recall, ndcg]).all():
                raise ArithmeticError(f"non-finite metrics in {folder} at epoch {epoch}")
            log.writerow([epoch, epoch_loss, recall, ndcg, train_s, eval_s])
            f.flush()
            if ndcg > best:
                best, best_epoch = ndcg, epoch
                if not screen:
                    best_x = x.detach().clone()
            if epoch - best_epoch >= cfg["patience"]:
                break
    if not screen:
        if best_x is None:
            raise RuntimeError("no valid checkpoint")
        torch.save(best_x.cpu(), folder / "initial.pt")
    info = {
        "seed": seed, "alpha": alpha, "epochs": epoch, "best_epoch": best_epoch,
        "valid_ndcg20": best, "seconds": time.perf_counter() - start,
        "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
    }
    write_json(folder / "done.json", info)
    print(f"{folder}: valid={best:.6f} epoch={best_epoch}/{epoch} {info['seconds']:.1f}s", flush=True)
    return info


def study(cfg: dict, root: Path, name: str) -> None:
    out = root / name
    if (out / "results.json").exists():
        print("Completed:", name)
        return
    data = Dataset(Path("data") / name, "cuda")
    print(name, data.stats, flush=True)
    selected: dict[str, tuple[float, ...] | None] = {"A": None, "B": (1.,) * 4}
    trials = []
    for group, grid in candidates(cfg).items():
        runs: list[dict] = []
        for index, alpha in enumerate(grid, 1):
            trial = fit(data, cfg, out / f"screen/{group}{index}", cfg["screen_seed"], alpha, screen=True)
            runs.append({"group": group, "candidate": index, **trial})
        trials.extend(runs)
        winner = max(runs, key=lambda row: row["valid_ndcg20"])
        selected[group] = tuple(winner["alpha"])
    write_json(out / "selection.json", {"selected": selected, "trials": trials})
    print("Frozen:", selected, flush=True)
    runs: list[dict] = []
    for seed in cfg["seeds"]:
        for group, alpha in selected.items():
            folder = out / f"confirm/{seed}/{group}"
            trial = fit(data, cfg, folder, seed, alpha, screen=False)
            runs.append({"group": group, **trial})

    # Test labels are not loaded until all model selection for this dataset has ended.
    test = data.targets("test")
    for row in runs:
        path = out / f"confirm/{row['seed']}/{row['group']}/initial.pt"
        x = torch.load(path, weights_only=True, map_location=data.device)
        _, restored = evaluate(data, x, cfg["layers"], data.valid)
        if abs(restored - row["valid_ndcg20"]) > 1e-6:
            raise ValueError(f"validation replay mismatch: {path}")
        recall, ndcg = evaluate(data, x, cfg["layers"], test)
        row.update(test_recall20=recall, test_ndcg20=ndcg)
    write_json(out / "results.json", {"stats": data.stats, "runs": runs})
    print(f"{name} test evaluation complete: {len(runs)} frozen runs", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=Path("configs/protocol.toml"))
    parser.add_argument("--out", type=Path, default=Path("outputs/main"))
    args = parser.parse_args()
    cfg = tomllib.loads(args.protocol.read_text(encoding="utf-8"))
    if cfg["screen_seed"] in cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("screen and confirmation seeds must be distinct")
    for line in Path("configs/upstream.txt").read_text().splitlines():
        oid, name = line.split()
        if name.startswith("dataset/"):
            blob = (Path("data") / name.removeprefix("dataset/")).read_bytes()
            if hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest() != oid:
                raise ValueError(f"split differs from official release: {name}")
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), Path("src/dataset.py"), Path("src/lightgcn.py"),
             Path("configs/upstream.txt"), Path("uv.lock")]
    meta = {
        "config": cfg, "revision": REVISION, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "sha256": {f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in files},
    }
    record = root / "manifest.json"
    if record.exists() and json.loads(record.read_text()) != meta:
        raise ValueError("protocol, hardware or code changed; use a new --out")
    write_json(record, meta)
    for name in cfg["datasets"]:
        study(cfg, root, name)


if __name__ == "__main__":
    main()
