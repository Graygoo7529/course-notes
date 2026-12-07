"""论文五组统一矢量配图生成测试：验证无网络条件下 SVG 与 PDF 双格式导出。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from midterm_cib.paper_figures import build_all_paper_figures


class PaperFiguresTests(unittest.TestCase):
    def test_build_all_paper_figures_exports_svg_and_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "outputs"
            fig_dir = root / "figures"
            for sub in ("foundation", "anomaly", "coordination/jev_merged", "synthesis"):
                (out / sub).mkdir(parents=True, exist_ok=True)

            # 1. Foundation fixtures
            pd.DataFrame(
                {
                    "day": ["2024-02-25", "2024-03-03", "2024-03-08"],
                    "text_mode": ["narrative", "short_slogan", "empty"],
                    "anchor_pattern": ["no_anchor", "no_anchor", "unreadable"],
                    "posts": [100, 150, 80],
                }
            ).to_csv(out / "foundation/daily.csv", index=False)
            seconds = {
                f":{s:02d}": {
                    "slots_at_second": 20,
                    "observed": 35 if s == 0 else (18 if s == 1 else 6),
                    "null_mean": 10.0,
                    "null_central_95": [5, 15],
                    "null_ge_observed": 0,
                }
                for s in range(60)
            }
            (out / "foundation/clock.json").write_text(
                json.dumps({"p_00_one_sided": 0.001, "seconds": seconds}),
                encoding="utf-8",
            )

            # 2. Anomaly fixtures
            pd.DataFrame(
                {
                    "excel_row": list(range(2, 112)),
                    "likes": [i % 15 for i in range(110)],
                    "shares": [25 if i % 30 == 0 else (i % 8) for i in range(110)],
                    "bin_lower": [0.0] * 110,
                    "share_tail": [0.005 if i % 30 == 0 else 0.5 for i in range(110)],
                    "high_share": pd.array([i % 30 == 0 for i in range(110)], dtype="boolean"),
                }
            ).to_parquet(out / "anomaly/02_post_anomalies.parquet", index=False)

            pd.DataFrame(
                {
                    "account_id": ["U01", "U02", "U03", "U04"],
                    "eligible": [True, True, False, False],
                    "hour_fraction": [0.4, 0.85, np.nan, np.nan],
                    "step_fraction": [0.95, 0.15, np.nan, np.nan],
                    "if_percentile": [98.0, 42.0, np.nan, np.nan],
                }
            ).to_parquet(out / "anomaly/02_account_anomalies.parquet", index=False)

            pd.DataFrame(
                {
                    "group": ["any", "any", "any"],
                    "feature": ["hour_fraction", "body_reuse", "step_fraction"],
                    "case_mean": [0.196, 0.229, 0.465],
                    "control_mean": [0.213, 0.183, 0.343],
                }
            ).to_csv(out / "anomaly/clock_matched.csv", index=False)

            pd.DataFrame(
                {
                    "case": ["fixed_step"] * 4 + ["hour_burst"] * 4,
                    "excel_row": list(range(2, 10)),
                    "account_id": ["U01"] * 4 + ["U02"] * 4,
                    "pub_time": pd.to_datetime(
                        [0, 300, 600, 900, 0, 12, 45, 210],
                        unit="s",
                        origin="2024-03-08",
                    ),
                    "body": ["合成正文"] * 8,
                    "duration_s": [30] * 8,
                    "likes": [5] * 8,
                    "shares": [1] * 8,
                }
            ).to_parquet(out / "anomaly/case_rows.parquet", index=False)

            # 3. Coordination Jev merged fixtures
            pd.DataFrame(
                {
                    "u": ["U01", "U01", "U02"],
                    "v": ["U02", "U03", "U03"],
                    "q_main": [0.0001, 0.0005, 0.002],
                    "distinct_texts": [3, 2, 1],
                    "rewrite_events": [0, 1, 0],
                    "significant": [True, True, True],
                    "window_min": [60, 60, 60],
                }
            ).to_parquet(out / "coordination/jev_merged/03_validated_edges.parquet", index=False)

            pd.DataFrame(
                {
                    "account_id": ["U01", "U02", "U03", "U01", "U02", "U03"],
                    "excel_row": [2, 3, 4, 5, 6, 7],
                    "pub_time": pd.to_datetime(
                        [
                            "2024-03-06 10:00:00",
                            "2024-03-06 10:02:00",
                            "2024-03-06 10:03:00",
                            "2024-03-11 10:00:00",
                            "2024-03-11 10:01:30",
                            "2024-03-11 10:03:10",
                        ]
                    ),
                    "duration_s": [30] * 6,
                    "body_id": ["b1"] * 3 + ["b2"] * 3,
                    "family_id": ["b1"] * 3 + ["b2"] * 3,
                    "event_id": [1, 1, 1, 2, 2, 2],
                    "representative": [True] * 6,
                    "window_min": [60] * 6,
                    "scope": ["jev_cosine_0.95"] * 6,
                    "lag_s": [0.0, 120.0, 180.0, 0.0, 90.0, 190.0],
                }
            ).to_csv(out / "coordination/jev_merged/03_lead_witness.csv", index=False)

            # 4. Synthesis fixtures
            pd.DataFrame(
                {
                    "account_id": ["U01", "U02", "U03", "U04"],
                    "eligible": [True, True, False, False],
                    "if_percentile": [98.0, 42.0, np.nan, np.nan],
                    "lit_sig_partners": [1, 1, 1, 0],
                    "lit_cross_text_partners": [1, 1, 1, 0],
                    "jev_sig_partners": [2, 2, 2, 0],
                    "gained_in_jev095": [False, False, False, False],
                    "lost_in_jev095": [False, False, False, False],
                }
            ).to_parquet(out / "synthesis/04_role_synthesis.parquet", index=False)

            ec_rows = []
            for subset in ("random_baseline", "coord_witness_literal", "coord_witness_jev095", "high_share"):
                for axis in ("controversy", "mourning", "commerce"):
                    ec_rows.append(
                        {
                            "subset": subset,
                            "text_scope": "narrative_only",
                            "axis": axis,
                            "n_posts": 50,
                            "present_pct": 8.0,
                            "unique_present_pct": 9.0,
                            "present_without_top_body_pct": 3.29 if subset == "coord_witness_literal" else 7.5,
                        }
                    )
            pd.DataFrame.from_records(ec_rows).to_csv(out / "synthesis/04_ecology_comparison.csv", index=False)

            pd.DataFrame(
                {
                    "day": ["2024-02-25", "2024-03-03", "2024-03-08"],
                    "total_posts": [2000, 5600, 8600],
                    "high_share_share_pct": [15.0, 10.0, 4.0],
                    "coord_jev_share_pct": [0.0, 0.7, 6.2],
                    "coord_lit_share_pct": [0.0, 0.6, 2.1],
                }
            ).to_csv(out / "synthesis/04_daily_dynamics.csv", index=False)

            paths = build_all_paper_figures(outputs_dir=out, fig_dir=fig_dir)
            self.assertEqual(len(paths), 10)
            for p in paths:
                self.assertTrue(p.is_file())
                self.assertGreater(p.stat().st_size, 500)


if __name__ == "__main__":
    unittest.main()
