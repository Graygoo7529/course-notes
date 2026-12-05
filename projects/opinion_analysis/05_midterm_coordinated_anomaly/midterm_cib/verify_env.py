"""环境、数据源与在线模型基础设施核验入口。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_SHEET,
    DEFAULT_WORKBOOK,
    EXPECTED_COLUMNS,
    OUTPUTS_DIR,
    RECORD_DEDUP_FIELDS,
    sha256_file,
)
from .credentials import check_credentials_status
from .models import (
    GLMEmbeddingClient,
    JevClient,
    PAIRWISE_CLAIM_QUESTIONS,
    format_pair_state,
)

LIBRARIES = (
    "numpy",
    "pandas",
    "pyarrow",
    "openpyxl",
    "scipy",
    "scikit-learn",
    "networkx",
    "matplotlib",
)

# 合成冒烟测试句（不读取、不外发任何真实工作簿内容，同时验证“高向量相似但立场反转”的判别能力）
SYNTHETIC_ANCHOR = "某大型连锁超市整面饮料货架摆满农夫山泉，居然一瓶娃哈哈都看不到。"
SYNTHETIC_SWAPPED = "某大型连锁超市整面饮料货架摆满娃哈哈，居然一瓶农夫山泉都看不到。"
SYNTHETIC_PARAPHRASE = "逛大商超发现饮品区全是农夫山泉旗下产品，货架上完全没见到娃哈哈的身影。"


def audit_workbook(workbook_path: Path) -> dict[str, Any]:
    """只读校验原始 Excel 工作簿的结构、规模与文件摘要。"""
    if not workbook_path.is_file():
        return {"exists": False, "path": str(workbook_path)}
    frame = pd.read_excel(workbook_path, sheet_name=DEFAULT_SHEET)
    cols = tuple(frame.columns.tolist())
    if cols != EXPECTED_COLUMNS:
        raise ValueError(f"工作簿列名不符合预期：{cols}")
    dedup = frame.drop_duplicates(subset=list(RECORD_DEDUP_FIELDS))
    times = pd.to_datetime(dedup["发表时间"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    durations = pd.to_numeric(dedup["视频时长(秒)"], errors="coerce")
    return {
        "exists": True,
        "sha256": sha256_file(workbook_path),
        "sheet": DEFAULT_SHEET,
        "raw_rows": int(len(frame)),
        "dedup_rows": int(len(dedup)),
        "duplicates_removed": int(len(frame) - len(dedup)),
        "unique_nicknames": int(dedup["帐号昵称"].nunique()),
        "missing_descriptions": int(dedup["简介"].isna().sum()),
        "invalid_timestamps": int(times.isna().sum()),
        "missing_durations": int(durations.isna().sum()),
        "time_start": str(times.min()),
        "time_end": str(times.max()),
    }


def run_live_model_smoke() -> dict[str, Any]:
    """用三条合成例句分别验证 GLM embedding-3、Jev 决策接口与本地 SQLite 缓存命中。"""
    smoke: dict[str, Any] = {}

    try:
        emb_client = GLMEmbeddingClient()
        vecs, emb_stats_first = emb_client.encode(
            [SYNTHETIC_ANCHOR, SYNTHETIC_SWAPPED, SYNTHETIC_PARAPHRASE],
            allow_network=True,
        )
        _, emb_stats_second = emb_client.encode(
            [SYNTHETIC_ANCHOR, SYNTHETIC_SWAPPED, SYNTHETIC_PARAPHRASE],
            allow_network=False,
        )
        smoke["glm_embedding3"] = {
            "status": "ok",
            "first_call": emb_stats_first,
            "offline_cache_verify": emb_stats_second,
            "cosine_anchor_vs_swapped_brand": round(float(np.dot(vecs[0], vecs[1])), 4),
            "cosine_anchor_vs_true_paraphrase": round(float(np.dot(vecs[0], vecs[2])), 4),
        }
    except Exception as exc:  # noqa: BLE001
        smoke["glm_embedding3"] = {"status": "error", "detail": str(exc)}

    try:
        jev_client = JevClient()
        pair_states = [
            format_pair_state(SYNTHETIC_ANCHOR, SYNTHETIC_SWAPPED),
            format_pair_state(SYNTHETIC_ANCHOR, SYNTHETIC_PARAPHRASE),
        ]
        decisions, jev_stats_first = jev_client.decide_many(
            pair_states,
            PAIRWISE_CLAIM_QUESTIONS,
            allow_network=True,
            max_workers=2,
        )
        _, jev_stats_second = jev_client.decide_many(
            pair_states,
            PAIRWISE_CLAIM_QUESTIONS,
            allow_network=False,
        )
        smoke["jev_decision"] = {
            "status": "ok",
            "first_call": jev_stats_first,
            "offline_cache_verify": jev_stats_second,
            "anchor_vs_swapped_result": decisions[0]["answers"]["relation"],
            "anchor_vs_paraphrase_result": decisions[1]["answers"]["relation"],
        }
    except Exception as exc:  # noqa: BLE001
        smoke["jev_decision"] = {"status": "error", "detail": str(exc)}

    return smoke


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=DEFAULT_WORKBOOK, help="原始样本 Excel 路径")
    parser.add_argument("--skip-workbook", action="store_true", help="跳过 Excel 全表读取")
    parser.add_argument("--live", action="store_true", help="使用合成测试句联网验证 GLM embedding-3 与 Jev")
    args = parser.parse_args()

    report: dict[str, Any] = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "packages": {pkg: version(pkg) for pkg in LIBRARIES},
        "credentials_ready": check_credentials_status(),
    }
    if not args.skip_workbook:
        report["workbook_audit"] = audit_workbook(args.workbook)
    if args.live:
        report["live_model_smoke"] = run_live_model_smoke()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUTS_DIR / "env_verification.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
