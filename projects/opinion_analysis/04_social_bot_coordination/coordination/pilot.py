"""事件相关性盲测：固定抽样、离线推理、人工标注后才解盲。"""

import argparse
import json
from pathlib import Path
import random

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.worksheet.datavalidation import DataValidation

from .audit import PROJECT, workbook_hash
from .posts import ENTITY, describe

LABELS = ("直接讨论", "事件背景", "无关", "信息不足")
STRATA = ("related", "unrelated", "unknown_entity", "unknown_other")
HEADERS = ("编号", "正文", "类别", "原句（信息不足时写缺少什么）")
SEED = 20261129


def grams(text: str) -> set[str]:
    text = "".join(c for c in text if c.isalnum())
    return {text[i:i + 3] for i in range(len(text) - 2)} if len(text) >= 3 else {text}


def too_close(a: set[str], b: set[str]) -> bool:
    return len(a & b) >= 0.55 * len(a | b)


def sample_cases(posts: pd.DataFrame, seen_rows: set, per_stratum: int = 30) -> pd.DataFrame:
    """开发样本及同批近重复均避开。每个旧层只取有可读正文的唯一文本。"""
    seen = posts.loc[posts["excel_row"].isin(seen_rows)]
    if set(seen["excel_row"]) != seen_rows:
        raise ValueError("开发样本原行与工作簿不一致")
    blocked = [grams(s) for s in seen["body"].unique()]
    pool = posts.loc[posts["body_chars"] > 0].sort_values("excel_row").drop_duplicates("body").copy()
    unknown = pool["relevance"].eq("unknown")
    pool["stratum"] = pool["relevance"]
    entity = pool["body"].str.contains(ENTITY)
    pool.loc[unknown & entity, "stratum"] = "unknown_entity"
    pool.loc[unknown & ~entity, "stratum"] = "unknown_other"
    rng = random.Random(SEED)
    chosen = []
    for stratum in STRATA:
        items = pool.loc[pool["stratum"] == stratum, ["excel_row", "body"]].to_records(index=False).tolist()
        rng.shuffle(items)
        accepted = 0
        for row, body in items:
            g = grams(body)
            if any(too_close(g, prev) for prev in blocked):
                continue
            # 旧规则也只看盲标者看到的正文；抽样层来自保留标签的原基线。
            chosen.append((row, body, stratum, describe(body)[4]))
            blocked.append(g)
            accepted += 1
            if accepted == per_stratum:
                break
        if accepted != per_stratum:
            raise ValueError(f"{stratum} 不足 {per_stratum} 份可独立抽取的正文")
    rng.shuffle(chosen)
    cases = pd.DataFrame.from_records(chosen, columns=["excel_row", "body", "stratum", "rule"])
    cases.insert(0, "id", pd.Series([f"B{i:03d}" for i in range(1, len(chosen) + 1)]))
    return cases


def blind_sheet(cases: pd.DataFrame, path: Path) -> None:
    book = Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = "盲标"
    sheet.append(list(HEADERS))
    for i, (case, body) in enumerate(zip(cases["id"], cases["body"]), 2):
        sheet.cell(i, 1, case)
        cell = sheet.cell(i, 2, body)
        cell.data_type = "s"  # 正文是资料，即使以 = 开头也不执行 Excel 公式。
    choices = DataValidation(type="list", formula1=f'"{",".join(LABELS)}"', allow_blank=True)
    choices.showErrorMessage = True
    sheet.add_data_validation(choices)
    choices.add(f"C2:C{len(cases) + 1}")
    sheet.freeze_panes = "C2"
    for col, width in zip("ABCD", [10, 90, 18, 60]):
        sheet.column_dimensions[col].width = width
    book.save(path)
    book.close()


def prepare(source: Path, out: Path) -> None:
    manifest = json.loads((source / "manifest.json").read_text("utf-8"))
    ledger = PROJECT / "reviews"
    if manifest["input_sha256"] != json.loads((ledger / "source.json").read_text("utf-8"))["input_sha256"]:
        raise ValueError("版本不符：排除开发样本的原行只适用于已核验工作簿")
    seen = (set(pd.read_csv(ledger / "unknown.csv")["excel_row"])
            | set(pd.read_csv(ledger / "templates.csv")["anchor_row"])
            | set(pd.read_json(source / "relevance_review.jsonl", lines=True)["excel_row"]))
    posts = pd.read_parquet(source / "posts.parquet", columns=["excel_row", "body", "body_chars", "relevance"])
    cases = sample_cases(posts, seen)
    out.mkdir(parents=True, exist_ok=False)
    sealed = out / "sealed"
    sealed.mkdir()
    cases.to_parquet(sealed / "cases.parquet", index=False)
    blind_sheet(cases, out / "盲标.xlsx")
    report = {"input_sha256": manifest["input_sha256"], "seed": SEED, "excluded_anchor_rows": len(seen),
              "strata": cases["stratum"].value_counts().to_dict(),
              "cases_sha256": workbook_hash(sealed / "cases.parquet")}
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")


def frozen_cases(run: Path) -> pd.DataFrame:
    manifest = json.loads((run / "manifest.json").read_text("utf-8"))
    path = run / "sealed/cases.parquet"
    if workbook_hash(path) != manifest["cases_sha256"]:
        raise ValueError("抽样清单校验失败，不能混用不同版本的预测或标注")
    return pd.read_parquet(path)


def gold_labels(path: Path, cases: pd.DataFrame) -> dict:
    book = load_workbook(path, read_only=True)
    try:
        records = book["盲标"].values
        if tuple(next(records)) != HEADERS:
            raise ValueError("盲标表头已变化")
        bodies = cases.set_index("id")["body"].to_dict()
        labels = {}
        for case, body, label, quote in records:
            if case not in bodies or body != bodies[case] or case in labels:
                raise ValueError("盲标编号或正文与冻结清单不符")
            if label not in LABELS or not isinstance(quote, str) or not quote.strip():
                raise ValueError(f"{case} 尚无有效人工类别和依据，不生成准确率")
            if label != "信息不足" and quote.strip() not in body:
                raise ValueError(f"{case} 的依据需是正文中的连续原句")
            labels[case] = label
        if labels.keys() != bodies.keys():
            raise ValueError("盲标表缺少样本")
        return labels
    finally:
        book.close()


def evaluate(run: Path, gold: Path, jev_digest: str | None = None) -> None:
    cases = frozen_cases(run)
    cases["gold"] = cases["id"].map(gold_labels(gold, cases))
    prediction = pd.read_parquet(run / "sealed/nli.parquet")
    meta = json.loads((run / "sealed/nli_manifest.json").read_text("utf-8"))
    if (meta["cases_sha256"] != workbook_hash(run / "sealed/cases.parquet")
            or meta["predictions_sha256"] != workbook_hash(run / "sealed/nli.parquet")
            or set(cases["id"]) != set(prediction["id"])):
        raise ValueError("预测与本批样本不匹配")
    data = cases.merge(prediction[["id", "nli"]], on="id", validate="one_to_one")
    broad = {"直接讨论": "related", "事件背景": "related", "无关": "unrelated", "信息不足": "unknown"}
    data["gold_broad"] = data["gold"].map(broad)
    data["nli_broad"] = data["nli"].map(broad)
    if jev_digest:
        from .jev_trial import MODEL, candidates, read_permission

        digest = jev_digest.lower()
        approved = read_permission(run / "jev-permission.json", digest, candidates(cases))
        dest = run / "sealed" / f"jev-{digest}"
        choices = {}
        for case in approved:
            entry = json.loads((dest / f"{case}.json").read_text("utf-8"))
            if entry["model"] != MODEL or entry["choice"] not in LABELS:
                raise ValueError("Jev 结果版本或类别不符")
            choices[case] = entry["choice"]
        # 三方仅比较完全相同、已许可的子集，不把 12 篇和 120 篇的指标横比。
        data = data.loc[data["id"].isin(choices)].copy()
        data["jev"] = data["id"].map(choices)
        data["jev_broad"] = data["jev"].map(broad)
    out = run / (f"evaluation-jev-{jev_digest.lower()}" if jev_digest else "evaluation")
    out.mkdir(exist_ok=False)
    methods = [("rule", "gold_broad"), ("nli_broad", "gold_broad"), ("nli", "gold")]
    if jev_digest:
        methods.extend([("jev_broad", "gold_broad"), ("jev", "gold")])
    for method, truth in methods:
        counts = data.groupby(["stratum", truth, method], as_index=False).agg(count=("id", "size"))
        counts.to_csv(out / f"{method}_confusion.csv", index=False, encoding="utf-8-sig")
    columns = ["id", "excel_row", "stratum", "gold", "rule", "nli"] + (["jev"] if jev_digest else [])
    data[columns].to_csv(out / "comparison.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--baseline", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    predict = sub.add_parser("predict")
    predict.add_argument("--run", type=Path, required=True)
    score = sub.add_parser("evaluate")
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--gold", type=Path, required=True)
    score.add_argument("--jev-sha256", help="可选：只在同一批已许可且已完成 Jev 的子集上比较")
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            prepare(args.baseline, args.output)
        elif args.action == "predict":
            from .nli import predict_local
            predict_local(args.run, frozen_cases(args.run))
        else:
            evaluate(args.run, args.gold, args.jev_sha256)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
