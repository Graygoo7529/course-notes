"""论文图 5：个体分位与未评分侧栏 × 显著协同平面、三轴内容功能对比与 19 天周期轨迹。"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .config import SEED

AXIS_LABELS = {
    "controversy": ("品牌争议", "Controversy"),
    "mourning": ("人物悼念", "Mourning"),
    "commerce": ("交易导购", "Commerce"),
}


def render_synthesis_figure(
    role_df: pd.DataFrame,
    ecology_comp: pd.DataFrame,
    daily_df: pd.DataFrame,
    output: Path,
) -> None:
    """绘制三联综合图 synthesis_overview.svg（直接消费汇总表，不重复业务筛选）。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next(
        (f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei") if f in available),
        None,
    )

    def t(zh: str, en: str) -> str:
        return zh if font else en

    rng = np.random.default_rng(SEED)
    with mpl.rc_context(
        {
            "font.family": font or "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
        }
    ):
        fig = Figure(figsize=(13.4, 7.8), layout="constrained")
        outer = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0])
        left = outer[0].subgridspec(1, 2, width_ratios=[1.15, 3.85], wspace=0.06)
        right = outer[1].subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.14)

        ax_un = fig.add_subplot(left[0])
        ax_sc = fig.add_subplot(left[1], sharey=ax_un)
        ax_ec = fig.add_subplot(right[0])
        ax_dy = fig.add_subplot(right[1])

        # ---- Panel A: 未评分侧栏 + 已评分四象限平面 ----
        # 使用合并视图展示 60m 字面显著伙伴数，并用橙色空心标记标出 Jev>=0.95 新增显著节点。
        unscored = role_df.loc[~role_df["eligible"]].copy()
        scored = role_df.loc[role_df["eligible"]].copy()

        def y_pos(partners: pd.Series) -> np.ndarray:
            return np.log1p(partners.to_numpy(dtype=float))

        # 左侧栏：未评分 (<5 时刻)
        un_lit = unscored.loc[unscored["lit_sig_partners"].gt(0)]
        un_new = unscored.loc[unscored["gained_in_jev095"]]
        un_base_n = int((unscored["lit_sig_partners"].eq(0)).sum())
        if len(un_lit):
            jx = rng.uniform(-0.26, 0.26, size=len(un_lit))
            colors = np.where(un_lit["lit_cross_text_partners"].gt(0), "#266782", "#7f8c8d")
            ax_un.scatter(jx, y_pos(un_lit["lit_sig_partners"]), s=26, c=colors, alpha=0.82, zorder=3)
        if len(un_new):
            jx_new = rng.uniform(-0.26, 0.26, size=len(un_new))
            ax_un.scatter(
                jx_new,
                y_pos(un_new["jev_sig_partners"]),
                s=34,
                facecolors="none",
                edgecolors="#b55920",
                linewidths=1.2,
                marker="^",
                zorder=4,
            )
        ax_un.axhline(np.log1p(0.5), color="#888888", linestyle="--", linewidth=0.9)
        ax_un.text(
            0.0,
            0.06,
            t(f"无显著边\n{un_base_n:,}", f"Uncoord\n{un_base_n:,}"),
            ha="center",
            va="center",
            fontsize=8,
            color="#586166",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f4f6f7", "edgecolor": "#d0d7de"},
        )
        ax_un.text(
            0.0,
            np.log1p(12.5),
            t(f"字面: {len(un_lit)}\nJev+: +{len(un_new)}", f"Lit: {len(un_lit)}\nJev+: +{len(un_new)}"),
            ha="center",
            va="top",
            fontsize=8,
            color="#2c3e50",
        )
        ax_un.set_xlim(-0.55, 0.55)
        ax_un.set_xticks([0.0], [t("未评分\n(<5时刻)", "Unscored\n(<5 times)")])
        yticks = [0, 1, 2, 3, 5, 8, 13]
        ax_un.set_yticks(np.log1p(yticks), [str(v) for v in yticks])
        ax_un.set_ylim(-0.22, np.log1p(16))
        ax_un.set_ylabel(t("60 分钟 BiCM 显著协同伙伴数 (log1p 轴)", "Significant BiCM partners (60m, log1p scale)"))
        ax_un.set_title(t("A1  侧栏", "A1  Sidebar"), fontsize=10)

        # 右主平面：已评分账号 (N = 3,184)
        sc_uncoord = scored.loc[scored["lit_sig_partners"].eq(0) & ~scored["gained_in_jev095"]]
        if len(sc_uncoord):
            jy = rng.uniform(-0.14, 0.14, size=len(sc_uncoord))
            c_un = np.where(sc_uncoord["if_percentile"].ge(95.0), "#c97a63", "#cbd5e1")
            ax_sc.scatter(sc_uncoord["if_percentile"], jy, s=8, c=c_un, alpha=0.35, zorder=1)

        sc_lit = scored.loc[scored["lit_sig_partners"].gt(0)]
        if len(sc_lit):
            c_lit = np.where(sc_lit["lit_cross_text_partners"].gt(0), "#266782", "#7f8c8d")
            ax_sc.scatter(
                sc_lit["if_percentile"],
                y_pos(sc_lit["lit_sig_partners"]),
                s=30,
                c=c_lit,
                alpha=0.86,
                zorder=3,
            )
        sc_new = scored.loc[scored["gained_in_jev095"]]
        if len(sc_new):
            ax_sc.scatter(
                sc_new["if_percentile"],
                y_pos(sc_new["jev_sig_partners"]),
                s=38,
                facecolors="none",
                edgecolors="#b55920",
                linewidths=1.25,
                marker="^",
                zorder=4,
            )

        ax_sc.axhline(np.log1p(0.5), color="#888888", linestyle="--", linewidth=0.9)
        ax_sc.axvline(50.0, color="#b0b8c1", linestyle=":", linewidth=0.9)
        ax_sc.axvline(95.0, color="#a64b2a", linestyle="--", linewidth=1.0)
        ax_sc.set_xlim(-2, 102)
        ax_sc.tick_params(axis="y", labelleft=False)
        ax_sc.spines["left"].set_color("#cccccc")

        n_lt50_lit = int((sc_lit["if_percentile"] < 50.0).sum())
        n_50_95_lit = int(((sc_lit["if_percentile"] >= 50.0) & (sc_lit["if_percentile"] < 95.0)).sum())
        n_ge95_lit = int((sc_lit["if_percentile"] >= 95.0).sum())
        sc_jev = scored.loc[scored["jev_sig_partners"].gt(0)]
        n_lt50_jev = int((sc_jev["if_percentile"] < 50.0).sum())
        n_50_95_jev = int(((sc_jev["if_percentile"] >= 50.0) & (sc_jev["if_percentile"] < 95.0)).sum())
        n_ge95_jev = int((sc_jev["if_percentile"] >= 95.0).sum())
        n_hi_uncoord = int(((scored["lit_sig_partners"] == 0) & (scored["if_percentile"] >= 95.0)).sum())

        top_y = np.log1p(13.5)
        ax_sc.text(
            24.0,
            top_y,
            t(f"<P50 协同\n字面 {n_lt50_lit} | Jev {n_lt50_jev}", f"<P50 coord\nLit {n_lt50_lit} | Jev {n_lt50_jev}"),
            ha="center",
            va="top",
            fontsize=8,
            color="#266782",
        )
        ax_sc.text(
            72.5,
            top_y,
            t(f"P50–95 协同\n字面 {n_50_95_lit} | Jev {n_50_95_jev}", f"P50–95 coord\nLit {n_50_95_lit} | Jev {n_50_95_jev}"),
            ha="center",
            va="top",
            fontsize=8,
            color="#266782",
        )
        ax_sc.text(
            97.5,
            top_y,
            t(f"≥P95\n{n_ge95_lit}|{n_ge95_jev}", f"≥P95\n{n_ge95_lit}|{n_ge95_jev}"),
            ha="center",
            va="top",
            fontsize=8,
            color="#a64b2a",
        )
        ax_sc.text(
            97.5,
            0.26,
            t(f"仅个体≥P95\n{n_hi_uncoord}", f"IF≥P95 only\n{n_hi_uncoord}"),
            ha="right",
            va="bottom",
            fontsize=7.5,
            color="#a64b2a",
        )
        ax_sc.set_xlabel(t("个体组内孤立森林百分位 (满 5 个时刻，N = 3,184)", "Within-mask Isolation Forest percentile (N = 3,184)"))
        ax_sc.set_title(
            t("A2  个体行为分位 × 群体显著协同（双筛正交盲区）", "A2  Individual IF percentile vs. validated coordination"),
            fontsize=10,
        )
        ax_sc.legend(
            handles=[
                Line2D([], [], marker="o", color="w", markerfacecolor="#266782", markersize=6, label=t("字面跨文案协同", "Literal cross-text")),
                Line2D([], [], marker="o", color="w", markerfacecolor="#7f8c8d", markersize=6, label=t("字面单文案复发", "Literal single-text")),
                Line2D([], [], marker="^", color="w", markeredgecolor="#b55920", markerfacecolor="none", markersize=6.5, label=t("Jev≥0.95 新增节点", "Added in Jev>=0.95")),
            ],
            loc="center left",
            bbox_to_anchor=(0.02, 0.56),
            fontsize=7.8,
            framealpha=0.9,
        )

        # ---- Panel B: Jev 三轴内容功能对比（all_posts 口径） ----
        sub_ec = ecology_comp.loc[ecology_comp["text_scope"].eq("all_posts")].copy()
        n_by_sub = sub_ec.groupby("subset")["n_posts"].first().to_dict()
        series_specs = [
            (
                "random_baseline",
                t(f"全库随机基线 ({n_by_sub.get('random_baseline', 0)})", f"Random baseline ({n_by_sub.get('random_baseline', 0)})"),
                "#586166",
            ),
            (
                "coord_witness_literal",
                t(f"字面协同见证帖 ({n_by_sub.get('coord_witness_literal', 0)})", f"Literal coord witness ({n_by_sub.get('coord_witness_literal', 0)})"),
                "#266782",
            ),
            (
                "coord_witness_jev095",
                t(f"Jev 协同见证帖 ({n_by_sub.get('coord_witness_jev095', 0)})", f"Jev coord witness ({n_by_sub.get('coord_witness_jev095', 0)})"),
                "#b55920",
            ),
            (
                "high_share",
                t(f"同档高分享帖 ({n_by_sub.get('high_share', 0)})", f"High-share tail ({n_by_sub.get('high_share', 0)})"),
                "#a64b2a",
            ),
        ]
        axes_order = ["controversy", "mourning", "commerce"]
        x = np.arange(len(axes_order), dtype=float)
        width = 0.19
        offsets = np.linspace(-1.5 * width, 1.5 * width, len(series_specs))

        for offset, (subset_key, label, color) in zip(offsets, series_specs, strict=True):
            part = sub_ec.loc[sub_ec["subset"].eq(subset_key)].set_index("axis").reindex(axes_order)
            vals = part["present_pct"].to_numpy(dtype=float)
            lo = vals - part["present_ci95_low_pct"].to_numpy(dtype=float)
            hi = part["present_ci95_high_pct"].to_numpy(dtype=float) - vals
            bars = ax_ec.bar(x + offset, vals, width=width, label=label, color=color, alpha=0.9)
            ax_ec.errorbar(
                x + offset,
                vals,
                yerr=np.vstack([np.maximum(0.0, lo), np.maximum(0.0, hi)]),
                fmt="none",
                ecolor="#222222",
                elinewidth=0.9,
                capsize=2.2,
            )
            for bar, v in zip(bars, vals, strict=True):
                ax_ec.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 2.2,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color="#222222",
                )

        ax_ec.set_xticks(x, [t(*AXIS_LABELS[a]) for a in axes_order])
        ax_ec.set_ylim(0, min(105.0, float(sub_ec["present_ci95_high_pct"].max()) + 16.0))
        ax_ec.set_ylabel(t("Jev 判别 present 占比 (%)", "Jev 'present' rate (%)"))
        ax_ec.set_title(
            t("B  三轴非互斥内容功能对比（含 95% Wilson 区间）", "B  3-axis non-exclusive content function rates (95% CI)"),
            fontsize=10,
        )
        ax_ec.legend(fontsize=7.6, ncol=2, loc="upper right")

        # ---- Panel C: 19 天舆论周期声量与未触顶分享捕获占比 ----
        days_idx = np.arange(len(daily_df))
        day_labels = [str(d)[5:] for d in daily_df["day"]]
        ax_vol = ax_dy.twinx()
        ax_vol.spines["top"].set_visible(False)
        ax_vol.bar(
            days_idx,
            daily_df["total_posts"] / 1000.0,
            color="#dce3ea",
            alpha=0.55,
            width=0.72,
            label=t("全库日发帖量 (千条)", "Daily posts (k)"),
        )
        ax_vol.set_ylabel(t("全库日发帖 (千条)", "Total posts (k)"), color="#6c7a89", fontsize=8.5)
        ax_vol.tick_params(axis="y", labelcolor="#6c7a89", labelsize=8)
        ax_dy.set_zorder(ax_vol.get_zorder() + 1)
        ax_dy.patch.set_visible(False)

        ax_dy.plot(
            days_idx,
            daily_df["high_share_share_pct"],
            ".-",
            color="#a64b2a",
            linewidth=1.5,
            label=t("同档高分享帖占日分享 (%)", "High-share % of daily shares"),
        )
        ax_dy.plot(
            days_idx,
            daily_df["coord_jev_share_pct"],
            "s-",
            color="#b55920",
            linewidth=1.25,
            markersize=4,
            label=t("Jev 协同见证占日分享 (%)", "Jev coord % of daily shares"),
        )
        ax_dy.plot(
            days_idx,
            daily_df["coord_lit_share_pct"],
            "--",
            color="#266782",
            linewidth=1.2,
            label=t("字面协同见证占日分享 (%)", "Literal coord % of daily shares"),
        )

        for milestone, note_zh, note_en in (
            ("02-25", "02-25 逝世", "02-25 Passing"),
            ("03-03", "03-03 公开信", "03-03 Letter"),
            ("03-08", "03-08 争议峰", "03-08 Peak"),
        ):
            if milestone in day_labels:
                pos = day_labels.index(milestone)
                ax_dy.axvline(pos, color="#7f8c8d", linestyle=":", linewidth=0.85)

        tick_idx = list(range(0, len(day_labels), 2))
        ax_dy.set_xticks(tick_idx, [day_labels[i] for i in tick_idx], rotation=0, fontsize=8)
        ax_dy.set_ylabel(t("占当日未触顶总分享比例 (%)", "Share of daily uncapped shares (%)"))
        ax_dy.set_title(
            t("C  19 天周期：全库声量背景与异常/协同分享占比轨迹", "C  19-day lifecycle: daily volume & share capture"),
            fontsize=10,
        )
        ax_dy.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

        fig.savefig(output / "synthesis_overview.svg")
