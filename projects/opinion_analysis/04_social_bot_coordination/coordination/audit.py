"""核对工作簿的输入口径；不输出账号、文案或行级数据。"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT.parents[2] / "references" / "农夫山泉 视频号样本.xlsx"
SHEET = "Sheet1"
ACCOUNT = "帐号昵称"
TEXT = "简介"
TIME = "发表时间"
RECORD_FIELDS = (TIME, TEXT, "分享量", "点赞量", ACCOUNT, "视频时长(秒)")


def read_workbook(path: Path) -> pd.DataFrame:
    # 保留原字段用于精确去重；例如昵称 "NA" 不是空值。
    raw = pd.read_excel(
        path, sheet_name=SHEET, engine="openpyxl", dtype=object, keep_default_na=False
    )
    if set(raw.columns) != {"序号", *RECORD_FIELDS}:
        raise ValueError(f"{SHEET} 表头不符：需要 序号、{'、'.join(RECORD_FIELDS)}")

    return raw


def workbook_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit_workbook(path: Path) -> dict:
    raw = read_workbook(path)
    clean = raw.drop_duplicates(subset=list(RECORD_FIELDS))
    raw_accounts = raw[ACCOUNT].replace(r"^\s*$", pd.NA, regex=True).value_counts()
    accounts = clean[ACCOUNT].replace(r"^\s*$", pd.NA, regex=True).value_counts()
    times = pd.to_datetime(clean[TIME], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    valid = times.dropna()
    return {
        "input_sha256": workbook_hash(path),
        "sheet": SHEET,
        "raw": {
            "rows": len(raw),
            "nicknames": len(raw_accounts),
            "single_post_nicknames": int((raw_accounts == 1).sum()),
            "missing_descriptions": int(raw[TEXT].astype(str).str.strip().eq("").sum()),
        },
        "deduplicated_before_relevance_filter": {
            "rows": len(clean),
            "duplicates_removed": len(raw) - len(clean),
            "nicknames": len(accounts),
            "missing_nickname_rows": len(clean) - int(accounts.sum()),
            "nicknames_by_min_posts": {
                str(n): int((accounts >= n).sum()) for n in (5, 10, 20)
            },
            "invalid_or_missing_times": len(times) - len(valid),
            "first_time": valid.min().isoformat(sep=" ") if len(valid) else None,
            "last_time": valid.max().isoformat(sep=" ") if len(valid) else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/input_audit.json")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"找不到工作簿：{args.input}。请用 --input 指定本地 .xlsx 文件。")
    if args.output.suffix.lower() != ".json":
        parser.error("--output 需要 .json 路径，不要覆盖输入工作簿。")
    try:
        report = audit_workbook(args.input)
    except ValueError as exc:
        parser.error(str(exc))
    text = json.dumps(report, indent=2, ensure_ascii=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
