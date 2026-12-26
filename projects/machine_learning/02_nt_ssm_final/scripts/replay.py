"""Re-evaluate frozen ID tables with the pinned author's unmodified evaluation code."""

import argparse
import contextlib
import io
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts.prepare import ROOT
from scripts.summarize import load_json, validate, write_csv


@torch.no_grad()
def replay(root: Path, name: str, *, fixed: bool = False) -> list[dict]:
    sys.path.insert(0, str(ROOT / "upstream"))
    FileIO = import_module("data.loader").FileIO
    Metric = import_module("util.evaluation").Metric
    cfg = load_json(root / "manifest.json")["config"]
    folder = root / name
    if fixed:
        if name != "ml-1m":
            raise ValueError("the upstream run.sh reference is MovieLens-1M only")
        folder = folder / "fixed-run-sh"
        results = load_json(folder / "results.json")
        for row in results["runs"]:
            row["group"] = "run.sh"
    else:
        results = load_json(folder / "results.json")
        validate(cfg, load_json(folder / "selection.json"), results["runs"])
    splits = [FileIO.load_data_set(f"data/{name}/{part}.txt", "graph")
              for part in ("train", "valid", "test")]
    records = []
    for cls_name in ("LightGCN", "LightGCN_NT"):
        if fixed and cls_name == "LightGCN":
            continue
        cls = getattr(import_module("model.graph." + cls_name), cls_name)
        options = SimpleNamespace(
            model_name=cls_name, dataset=name, n_layer=cfg["layers"], embedding_size=cfg["dim"],
            item_ranking="10,20,40", learning_rate=cfg["lr"], batch_size=cfg["batch_size"],
            epoch=cfg["epochs"], reg_lambda=cfg["reg"], tau=cfg["tau"], loss_type="ssm",
            seed=0, gamma=0.5, alpha_iu=1., alpha_ii=1., alpha_uu=1., alpha_ui=1.,
            output_path="outputs",
        )
        # 这里只调用传播、预测、排序和评价；推理不使用训练中的四个 alpha。
        rec = cls(options, *splits)
        encoder = rec.model.cuda()
        for mapping in (rec.data.user, rec.data.item):
            if any(int(key) != idx for key, idx in mapping.items()):
                raise ValueError("upstream IDs are not in the order of the checkpoint")
        targets = rec.data.test_set
        if len(targets) != results["stats"]["test_users"]:
            raise ValueError("different test cohorts")
        for run in results["runs"]:
            if (run["group"] == "A") != (cls_name == "LightGCN"):
                continue
            path = (folder / str(run["seed"]) / "initial.pt" if fixed else
                    folder / f"confirm/{run['seed']}/{run['group']}/initial.pt")
            x = torch.load(path, weights_only=True, map_location="cuda")
            n = rec.data.user_num
            encoder.embedding_dict["user_emb"].copy_(x[:n])
            encoder.embedding_dict["item_emb"].copy_(x[n:])
            if cls_name == "LightGCN":
                rec.user_emb, rec.item_emb = encoder()
            else:
                user_even, user_odd, item_even, item_odd = encoder()
                rec.user_emb = user_even + user_odd
                rec.item_emb = item_even + item_odd
            with contextlib.redirect_stdout(io.StringIO()):  # upstream prints a progress bar per checkpoint
                ranked = {u: items[:20] for u, items in rec.test("test").items()}
            recall = Metric.recall(Metric.hits(targets, ranked), targets)
            ndcg = Metric.NDCG(targets, ranked, 20)
            records.append({
                "dataset": name, "group": run["group"], "seed": run["seed"],
                "official_recall20": recall, "official_ndcg20": ndcg,
                "recall_diff": recall - run["test_recall20"], "ndcg_diff": ndcg - run["test_ndcg20"],
            })
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["lastfm", "ml-1m"])
    parser.add_argument("--root", type=Path, default=Path("outputs/main"))
    parser.add_argument("--dest", type=Path, default=Path("results"))
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    records = replay(args.root, args.dataset, fixed=args.fixed)
    args.dest.mkdir(parents=True, exist_ok=True)
    suffix = "-fixed" if args.fixed else ""
    write_csv(args.dest / f"replay-{args.dataset}{suffix}.csv", records)
    max_error = max(abs(r[k]) for r in records for k in ("recall_diff", "ndcg_diff"))
    print(f"{len(records)} checkpoints, max |upstream - local|: {max_error:.8g}")
    if max_error > 5.1e-6:
        raise ValueError("difference exceeds five-place rounding; inspect ranks before reporting")
