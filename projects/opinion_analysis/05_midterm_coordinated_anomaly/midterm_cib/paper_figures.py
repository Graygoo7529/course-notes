"""统一学术排版规范生成论文全部 5 组配图（同时导出 SVG 供 Markdown 预览与矢量 PDF 供 LaTeX 编译）。"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Generator
from contextlib import contextmanager
import json
from math import ceil, sqrt
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.dates import DateFormatter
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import networkx as nx
import numpy as np
import pandas as pd

from .config import OUTPUTS_DIR, PROJECT_ROOT, SEED

DEFAULT_PAPER_FIG_DIR = PROJECT_ROOT / "paper" / "figures"

# 全文统一学术配色（深海蓝 / 赭石橙 / 陶土红 / 石板灰）
C_BLUE = "#266782"
C_LIGHT_BLUE = "#6ba3be"
C_OCHRE = "#b55920"
C_TERRA = "#a64b2a"
C_SLATE = "#586166"
C_GRAY = "#7f8c8d"
C_WASH = "#dce3ea"


def _detect_cjk_font() -> str | None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    return next(
        (f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei") if f in available),
        None,
    )


@contextmanager
def _paper_rc() -> Generator[tuple[str | None, Callable[[str, str], str]], None, None]:
    font = _detect_cjk_font()

    def t(zh: str, en: str) -> str:
        return zh if font else en

    with mpl.rc_context(
        {
            "font.family": font or "DejaVu Sans",
            "font.size": 8.8,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#4a5568",
            "axes.linewidth": 0.85,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    ):
        yield font, t


def _save_dual(fig: Figure, fig_dir: Path, stem: str) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = [fig_dir / f"{stem}.svg", fig_dir / f"{stem}.pdf"]
    for path in paths:
        fig.savefig(path)
    return paths


def render_fig1_corpus_and_clock(foundation_dir: Path, fig_dir: Path) -> list[Path]:
    """图 1：19 天四类可观测文本形态构成 + 分钟内 60 秒跨日复现分层置换对照。"""
    daily = pd.read_csv(foundation_dir / "daily.csv")
    clock = json.loads((foundation_dir / "clock.json").read_text("utf-8"))

    with _paper_rc() as (_, t):
        fig = Figure(figsize=(11.4, 6.5), layout="constrained")
        ax1, ax2 = fig.subplots(2, 1, gridspec_kw={"height_ratios": [1.05, 1.0]})

        modes = (
            daily.pivot_table(index="day", columns="text_mode", values="posts", aggfunc="sum", fill_value=0)
            .sort_index()
        )
        order = ["narrative", "short_slogan", "tag_only", "empty"]
        modes = modes.reindex(columns=[c for c in order if c in modes.columns], fill_value=0)
        totals = modes.sum(axis=0).to_dict()
        mode_meta = {
            "narrative": (t(f"叙事正文 (≥10字, {totals.get('narrative', 0):,})", f"Narrative (>=10 chars, {totals.get('narrative', 0):,})"), C_BLUE),
            "short_slogan": (t(f"短口号 (1–9字, {totals.get('short_slogan', 0):,})", f"Short slogan (1-9 chars, {totals.get('short_slogan', 0):,})"), C_LIGHT_BLUE),
            "tag_only": (t(f"仅含话题标签 ({totals.get('tag_only', 0):,})", f"Tag only ({totals.get('tag_only', 0):,})"), "#d99b66"),
            "empty": (t(f"无文字简介 ({totals.get('empty', 0):,})", f"Empty description ({totals.get('empty', 0):,})"), "#cfd8df"),
        }
        dates = pd.to_datetime(modes.index)
        ax1.stackplot(
            dates,
            *[modes[col].to_numpy() for col in modes.columns],
            labels=[mode_meta[col][0] for col in modes.columns],
            colors=[mode_meta[col][1] for col in modes.columns],
            alpha=0.88,
        )
        peak_y = float(modes.sum(axis=1).max())
        for day_str, zh_note, en_note, y_frac in (
            ("2024-02-25", "02-25 宗庆后逝世", "02-25 Passing", 0.36),
            ("2024-03-03", "03-03 公开信发布", "03-03 Open letter", 0.96),
            ("2024-03-08", "03-08 包装与渠道争议升温", "03-08 Controversy peak", 0.96),
        ):
            ts = pd.Timestamp(day_str)
            if dates.min() <= ts <= dates.max():
                ax1.axvline(ts, color="#4a5568", linestyle=":", linewidth=0.9)
                ax1.text(
                    ts,
                    peak_y * y_frac,
                    " " + t(zh_note, en_note),
                    va="top",
                    ha="left",
                    fontsize=7.6,
                    color="#2d3748",
                )
        ax1.xaxis.set_major_formatter(DateFormatter("%m-%d"))
        ax1.grid(axis="y", color="#e2e8f0", linewidth=0.6, alpha=0.7)
        ax1.set_ylabel(t("日发帖记录数", "Daily retained posts"))
        ax1.set_title(
            t("A  19 天检索观察窗口的文本形态分布（去重后共 110,632 条记录）", "A  Daily post volume by observable text mode (110,632 retained records)")
        )
        ax1.legend(loc="upper left", ncol=2, framealpha=0.92)

        sec_items = [clock["seconds"][f":{s:02d}"] for s in range(60)]
        x = np.arange(60)
        low, high = np.array([v["null_central_95"] for v in sec_items]).T
        mean_vals = np.array([v["null_mean"] for v in sec_items])
        obs_vals = np.array([v["observed"] for v in sec_items])

        ax2.fill_between(
            x,
            low,
            high,
            color="#cfe2ee",
            alpha=0.85,
            label=t("日期×小时分层置换逐秒 95% 区间（999 次，非同时带）", "95% pointwise stratified permutation interval (999 draws)"),
        )
        ax2.plot(x, mean_vals, color=C_BLUE, linewidth=1.3, label=t("分层置换均值", "Stratified permutation mean"))
        ax2.plot(x, obs_vals, "o-", color=C_TERRA, markersize=3.5, linewidth=1.15, label=t("实测跨日复现昵称数", "Observed cross-day recurrent accounts"))

        s00, s01 = sec_items[0], sec_items[1]
        ax2.annotate(
            t(
                f":00 秒实测 {s00['observed']} 个昵称\n(置换均值 {s00['null_mean']:.1f}, p = {clock['p_00_one_sided']:.3f})",
                f":00 observed {s00['observed']}\n(null mean {s00['null_mean']:.1f}, p = {clock['p_00_one_sided']:.3f})",
            ),
            xy=(0, s00["observed"]),
            xytext=(3.2, s00["observed"] - 22),
            fontsize=7.8,
            color=C_TERRA,
            arrowprops={"arrowstyle": "->", "color": C_TERRA, "lw": 0.85},
        )
        ax2.annotate(
            t(f":01 秒实测 {s01['observed']} (均值 {s01['null_mean']:.1f})", f":01 observed {s01['observed']} (mean {s01['null_mean']:.1f})"),
            xy=(1, s01["observed"]),
            xytext=(4.5, s01["observed"] + 34),
            fontsize=7.8,
            color=C_OCHRE,
            arrowprops={"arrowstyle": "->", "color": C_OCHRE, "lw": 0.85},
        )
        ticks = list(range(0, 60, 5))
        ax2.set_xticks(ticks, [f":{s:02d}" for s in ticks])
        ax2.set_xlim(-1.0, 59.8)
        ax2.set_ylim(0, max(float(obs_vals.max()) * 1.13, 390.0))
        ax2.grid(axis="y", color="#e2e8f0", linewidth=0.6, alpha=0.7)
        ax2.set_xlabel(t("分钟内秒位 (:00–:59)", "Second within minute (:00-:59)"))
        ax2.set_ylabel(t("跨两日及以上命中的昵称数", "Accounts hitting second on >=2 dates"))
        ax2.set_title(
            t("B  各秒位跨日复现的昵称数", "B  Cross-day recurrent accounts by second")
        )
        ax2.legend(loc="upper right", framealpha=0.92)

        return _save_dual(fig, fig_dir, "fig1_corpus_and_clock")


def render_fig2_temporal_cadence(anomaly_dir: Path, fig_dir: Path) -> list[Path]:
    """图 2：同量同天分层匹配对照、可估步长账号联合分布与固定步长/脉冲两个原行间隔序列。"""
    acc = pd.read_parquet(anomaly_dir / "02_account_anomalies.parquet").set_index("account_id")
    matched = pd.read_csv(anomaly_dir / "clock_matched.csv")
    evidence = pd.read_parquet(anomaly_dir / "case_rows.parquet")

    with _paper_rc() as (_, t):
        fig = Figure(figsize=(11.4, 7.2), layout="constrained")
        a, b, c, d = fig.subplots(2, 2).flat

        metrics = ["hour_fraction", "body_reuse", "step_fraction"]
        a.set_ylim(0, 62)
        a.grid(axis="y", color="#e2e8f0", linewidth=0.6, alpha=0.7)
        if len(matched):
            m = matched.loc[matched["group"].eq("any")].set_index("feature").reindex(metrics)
            x = np.arange(len(metrics))
            for dx, col, label, color in (
                (-0.18, "case_mean", t("跨日复现 :00 或 :01", "Recurrent :00 or :01"), C_TERRA),
                (0.18, "control_mean", t("同量同天未复现对照", "Matched control"), C_BLUE),
            ):
                vals = 100.0 * m[col].to_numpy(dtype=float)
                bars = a.bar(x + dx, vals, 0.34, label=label, color=color, alpha=0.9)
                for bar, val in zip(bars, vals, strict=True):
                    a.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        val + 1.1,
                        f"{val:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7.6,
                        color="#2d3748",
                    )
            a.set_xticks(
                x,
                [
                    t("1 小时最大集中度", "1h concentration"),
                    t("可读正文复用率", "Body reuse"),
                    t("最长会话步长锁定率", "Modal-step locking"),
                ],
            )
            a.legend(loc="upper left", framealpha=0.92)
        a.set_ylabel(t("分层加权均值 (%)", "Stratified matched mean (%)"))
        a.set_title(t("A  同发帖量档×确切活跃天数分层匹配对照", "A  Volume x exact-day matched comparison"))

        s = acc.loc[acc["step_fraction"].notna()]
        b.scatter(100.0 * s["hour_fraction"], 100.0 * s["step_fraction"], s=14, alpha=0.38, color=C_BLUE)
        for kind, color, offset, note_zh, note_en in (
            ("fixed_step", C_TERRA, (-68, -16), " (300s排程)", " (300s step)"),
            ("hour_burst", C_OCHRE, (7, 6), " (单时67时刻)", " (67/1h)"),
        ):
            rows = evidence.loc[evidence["case"].eq(kind)]
            if not rows.empty:
                uid = str(rows["account_id"].iloc[0])
                if uid in s.index:
                    hx = 100.0 * float(s.at[uid, "hour_fraction"])
                    sy = 100.0 * float(s.at[uid, "step_fraction"])
                    b.scatter([hx], [sy], s=46, facecolors="none", edgecolors=color, linewidths=1.5, zorder=4)
                    b.annotate(
                        uid + t(note_zh, note_en),
                        xy=(hx, sy),
                        xytext=offset,
                        textcoords="offset points",
                        fontsize=7.6,
                        color=color,
                        fontweight="bold",
                    )
        b.grid(color="#e2e8f0", linewidth=0.6, alpha=0.6)
        b.set_xlabel(t("单小时最大发帖集中度 (%)", "Peak 1-hour concentration (%)"))
        b.set_ylabel(t("最长会话内众数步长 (±2秒) 命中率 (%)", "Longest-session modal-step hit rate (%)"))
        b.set_title(t(f"B  可估计会话步长的 {len(s):,} 个活跃昵称分布", f"B  {len(s):,} accounts with estimable session cadence"))

        for ax, kind, title_zh, title_en, color in (
            (c, "fixed_step", "C  固定步长排程案例", "C  Fixed-step cadence case", C_TERRA),
            (d, "hour_burst", "D  单小时密集脉冲案例", "D  1-hour burst case", C_OCHRE),
        ):
            rows = evidence.loc[evidence["case"].eq(kind)]
            ax.grid(axis="y", color="#e2e8f0", linewidth=0.6, alpha=0.7)
            ax.set_xlabel(t("会话/窗口内相邻发布间隔序号", "Consecutive inter-post gap index"))
            ax.set_ylabel(t("相邻时刻间隔（秒）", "Inter-post gap (seconds)"))
            if not rows.empty:
                uid = str(rows["account_id"].iloc[0])
                gaps = pd.to_datetime(rows["pub_time"]).drop_duplicates().sort_values().diff().dt.total_seconds().dropna()
                idx = np.arange(1, len(gaps) + 1)
                ax.plot(idx, gaps.to_numpy(), "o-", markersize=3.4, linewidth=0.95, color=color)
                if kind == "fixed_step":
                    ax.axhline(300.0, color=C_SLATE, linestyle="--", linewidth=0.85, label=t("300 秒基准线", "300s reference"))
                    ax.set_ylim(285, 315)
                    ax.legend(loc="upper right")
                ax.set_title(t(f"{title_zh} · {uid}（{len(gaps)} 个连续间隔）", f"{title_en} · {uid} ({len(gaps)} gaps)"))
            else:
                ax.set_title(t(title_zh, title_en))

        return _save_dual(fig, fig_dir, "fig2_temporal_cadence")


def render_fig3_interaction_tail(anomaly_dir: Path, fig_dir: Path) -> list[Path]:
    """图 3：点赞离散聚焦结构、未触顶赞转联合分布与分箱条件分享分位包络。"""
    it = pd.read_parquet(anomaly_dir / "02_post_anomalies.parquet")

    with _paper_rc() as (_, t):
        fig = Figure(figsize=(11.4, 4.6), layout="constrained")
        a, b = fig.subplots(1, 2)

        valid = it.loc[it["share_tail"].notna()]
        hb = a.hexbin(
            np.log1p(valid["likes"]),
            np.log1p(valid["shares"]),
            gridsize=52,
            bins="log",
            mincnt=1,
            cmap="Blues",
        )
        cb = fig.colorbar(hb, ax=a, pad=0.02, aspect=28)
        cb.set_label(t("网格帖子数 (对数色阶)", "Posts per hexbin (log scale)"), fontsize=7.8)

        high = valid.loc[valid["high_share"].fillna(False)]
        a.scatter(
            np.log1p(high["likes"]),
            np.log1p(high["shares"]),
            s=8,
            alpha=0.48,
            color=C_TERRA,
            label=t(f"同箱上尾 ≤1% 且分享 ≥20 ({len(high)} 帖)", f"Within-bin top 1% & shares >=20 ({len(high)})"),
        )
        a.set_xlabel(t("log(1 + 观测点赞量)", "log(1 + observed likes)"))
        a.set_ylabel(t("log(1 + 观测分享量)", "log(1 + observed shares)"))
        a.set_title(t(f"A  双未触顶帖互动分布（{len(valid):,} 帖）", f"A  Uncapped interactions ({len(valid):,} posts)"))
        a.legend(loc="upper left", framealpha=0.92)

        groups = valid.groupby("bin_lower")["shares"]
        q = groups.quantile([0.50, 0.95, 0.99]).unstack().loc[groups.size().ge(100)]
        x_q = np.log1p(q.index.astype(float))
        for quantile, label_zh, label_en, color, style in (
            (0.99, "P99 分位线（右尾复核基准）", "P99 quantile", C_TERRA, "o-"),
            (0.95, "P95 分位线", "P95 quantile", C_BLUE, "s--"),
            (0.50, "P50 中位数线", "P50 median", C_SLATE, ".:"),
        ):
            b.plot(
                x_q,
                np.log1p(q[quantile].to_numpy(dtype=float)),
                style,
                markersize=3.8,
                linewidth=1.2,
                color=color,
                label=t(label_zh, label_en),
            )
        b.axhline(np.log1p(20.0), color=C_GRAY, linestyle="--", linewidth=0.85, label=t("最低分享门槛 (20 次)", "Min share floor (20)"))
        b.grid(color="#e2e8f0", linewidth=0.6, alpha=0.7)
        b.set_xlabel(t("log(1 + 点赞研究分箱下界)", "log(1 + like-bin lower bound)"))
        b.set_ylabel(t("log(1 + 同箱分享分位数)", "log(1 + conditional share quantile)"))
        b.set_title(t("B  各点赞分箱的条件分享包络（每箱至少 100 帖）", "B  Conditional share quantiles by like bin (n >= 100)"))
        b.legend(loc="upper left", framealpha=0.92)

        return _save_dual(fig, fig_dir, "fig3_interaction_tail")


def render_fig4_coordination_network(coord_dir: Path, anomaly_dir: Path, fig_dir: Path) -> list[Path]:
    """图 4：Jev>=0.95 主归并显著协同网络拓扑（叠加单号分位与改写边）+ 代表三人组跨日先后接力图。"""
    jev_dir = coord_dir / "jev_merged"
    edges = pd.read_parquet(jev_dir / "03_validated_edges.parquet")
    sig = edges.loc[edges["window_min"].eq(60) & edges["significant"]].copy()
    accounts = pd.read_parquet(anomaly_dir / "02_account_anomalies.parquet").set_index("account_id")
    witness = pd.read_csv(jev_dir / "03_lead_witness.csv")
    witness["pub_time"] = pd.to_datetime(witness["pub_time"])

    sig["weight"] = -np.log10(np.clip(sig["q_main"].to_numpy(dtype=float), 1e-300, 1.0))
    graph = nx.from_pandas_edgelist(sig, "u", "v", ["weight", "distinct_texts", "rewrite_events"])
    comps = sorted(nx.connected_components(graph), key=lambda g: (-len(g), sorted(g)))
    width = max(1, ceil(sqrt(len(comps))))
    coords: dict[str, np.ndarray] = {}
    triad_set = set(witness["account_id"].astype(str).unique())
    triad_box: tuple[float, float, float, float] | None = None

    for idx, nodes in enumerate(comps):
        sub = graph.subgraph(nodes)
        xy = nx.spring_layout(sub, seed=SEED, weight="weight", scale=0.82)
        offset = np.array([2.25 * (idx % width), -2.25 * (idx // width)], dtype=float)
        pts = []
        for acc, pos in xy.items():
            placed = np.asarray(pos, dtype=float) + offset
            coords[str(acc)] = placed
            pts.append(placed)
        if triad_set and triad_set.issubset({str(a) for a in nodes}):
            arr = np.vstack(pts)
            triad_box = (
                float(arr[:, 0].min() - 0.52),
                float(arr[:, 1].min() - 0.52),
                float(arr[:, 0].max() - arr[:, 0].min() + 1.04),
                float(arr[:, 1].max() - arr[:, 1].min() + 1.04),
            )

    with _paper_rc() as (_, t):
        fig = Figure(figsize=(13.2, 6.6), layout="constrained")
        ax_net, ax_lag = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.28, 1.0]})

        ax_net.axis("off")
        e_lit_cross = sig.loc[sig["rewrite_events"].eq(0) & sig["distinct_texts"].ge(2)]
        e_rew_cross = sig.loc[sig["rewrite_events"].gt(0) & sig["distinct_texts"].ge(2)]
        e_single = sig.loc[sig["distinct_texts"].eq(1)]

        for subset, color, style, lw in (
            (e_single, C_GRAY, "dashed", 1.05),
            (e_lit_cross, C_BLUE, "solid", 1.3),
            (e_rew_cross, C_OCHRE, "solid", 1.65),
        ):
            if len(subset):
                nx.draw_networkx_edges(
                    graph,
                    coords,
                    edgelist=list(zip(subset["u"], subset["v"], strict=True)),
                    edge_color=color,
                    style=style,
                    width=lw,
                    alpha=0.85,
                    ax=ax_net,
                )

        n_unscored, n_low, n_high = [], [], []
        for node in graph.nodes():
            p = accounts.at[str(node), "if_percentile"]
            if pd.isna(p):
                n_unscored.append(node)
            elif float(p) >= 95.0:
                n_high.append(node)
            else:
                n_low.append(node)

        if n_low:
            nx.draw_networkx_nodes(
                graph, coords, nodelist=n_low, node_size=62, node_color=C_LIGHT_BLUE, edgecolors=C_BLUE, linewidths=0.9, ax=ax_net
            )
        if n_unscored:
            nx.draw_networkx_nodes(
                graph, coords, nodelist=n_unscored, node_size=62, node_color="#ffffff", edgecolors="#2c3e50", linewidths=1.35, ax=ax_net
            )
        if n_high:
            nx.draw_networkx_nodes(
                graph, coords, nodelist=n_high, node_size=76, node_color=C_TERRA, edgecolors="#4a1c0d", linewidths=1.2, ax=ax_net
            )

        if triad_box is not None:
            rect = FancyBboxPatch(
                (triad_box[0], triad_box[1]),
                triad_box[2],
                triad_box[3],
                boxstyle="round,pad=0.08",
                fill=False,
                edgecolor=C_OCHRE,
                linestyle=":",
                linewidth=1.2,
            )
            ax_net.add_patch(rect)
            ax_net.text(
                triad_box[0] + triad_box[2] / 2.0,
                triad_box[1] + triad_box[3] + 0.12,
                t("图 B 接力分量", "Panel B component"),
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=C_OCHRE,
                fontweight="bold",
            )

        ax_net.set_title(
            t(
                f"A  60 分钟显著共发网络拓扑（同稿归并主图：{len(graph)} 个昵称，{len(sig)} 条显著边）",
                f"A  60-min validated coordination topology (Merged graph: {len(graph)} accounts, {len(sig)} edges)",
            )
        )
        ax_net.legend(
            handles=[
                Line2D([], [], color=C_BLUE, lw=1.4, label=t(f"字面跨文案边 ({len(e_lit_cross)})", f"Literal cross-text ({len(e_lit_cross)})")),
                Line2D([], [], color=C_OCHRE, lw=1.7, label=t(f"含同稿改写跨文案边 ({len(e_rew_cross)})", f"Rewrite-supported cross-text ({len(e_rew_cross)})")),
                Line2D([], [], color=C_GRAY, lw=1.1, ls="--", label=t(f"单文案循环复发边 ({len(e_single)})", f"Single-text loop ({len(e_single)})")),
                Line2D([], [], marker="o", color="w", markerfacecolor=C_TERRA, markeredgecolor="#4a1c0d", markersize=6.5, label=t(f"单号 IF ≥ P95 ({len(n_high)})", f"IF >= P95 ({len(n_high)})")),
                Line2D([], [], marker="o", color="w", markerfacecolor=C_LIGHT_BLUE, markeredgecolor=C_BLUE, markersize=6, label=t(f"已评分 IF < P95 ({len(n_low)})", f"Scored < P95 ({len(n_low)})")),
                Line2D([], [], marker="o", color="w", markerfacecolor="#ffffff", markeredgecolor="#2c3e50", markeredgewidth=1.35, markersize=6, label=t(f"未评分 <5时刻 ({len(n_unscored)})", f"Unscored <5 times ({len(n_unscored)})")),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=2,
            framealpha=0.94,
        )

        # Panel B: 代表三人组跨事件先后顺位接力
        ordered = witness.groupby("event_id")["pub_time"].min().sort_values()
        y_map = {int(eid): idx for idx, eid in enumerate(ordered.index)}
        for eid, y_val in y_map.items():
            sub_ev = witness.loc[witness["event_id"].eq(eid)]
            ax_lag.plot([0.0, float(sub_ev["lag_s"].max())], [y_val, y_val], color="#cbd5e1", linewidth=1.1, zorder=1)

        uniq_accs = [str(u) for u in witness["account_id"].unique()]
        acc_order = sorted(
            uniq_accs,
            key=lambda u: float(witness.loc[witness["account_id"].eq(u), "lag_s"].median()),
        )
        palette = [(C_BLUE, "o"), (C_OCHRE, "s"), (C_TERRA, "^")]
        for idx, uid in enumerate(acc_order):
            color, marker = palette[idx % len(palette)]
            g = witness.loc[witness["account_id"].eq(uid)]
            med = float(g["lag_s"].median())
            role_note = t("每次首发 0s", "First 0s") if med == 0.0 else t(f"中位 +{med:g}s", f"Median +{med:g}s")
            ax_lag.scatter(
                g["lag_s"],
                g["event_id"].map(y_map),
                s=42,
                color=color,
                marker=marker,
                label=f"{uid} ({role_note})",
                zorder=3,
            )

        ax_lag.set_yticks(
            list(y_map.values()),
            [f"{dt:%m-%d %H:%M}  (E{int(eid)})" for eid, dt in ordered.items()],
        )
        ax_lag.invert_yaxis()
        ax_lag.grid(axis="x", color="#e2e8f0", linewidth=0.6, alpha=0.7)
        ax_lag.set_xlabel(t("相对该事件组内首发成员的滞后时间（秒）", "Lag after earliest group member in event (seconds)"))
        ax_lag.set_ylabel(t("跨日代表稿共同事件（按首发时刻排序）", "Representative-script co-events (chronological)"))
        ax_lag.set_title(
            t(
                f"B  三个昵称跨 4 天、{len(ordered)} 种代表稿的发布顺序（{len(ordered)} 次同序）",
                f"B  Order across {len(ordered)} distinct scripts over 4 days",
            )
        )
        ax_lag.legend(loc="lower right", framealpha=0.92)

        return _save_dual(fig, fig_dir, "fig4_coordination_network")


def render_fig5_role_and_ecology(synthesis_dir: Path, fig_dir: Path) -> list[Path]:
    """图 5：个体分位与未评分侧栏汇合、叙事帖按帖/按稿三轴对比及发帖日累计分享占比。"""
    from .synthesis_figures import AXIS_LABELS

    role_df = pd.read_parquet(synthesis_dir / "04_role_synthesis.parquet")
    ecology_comp = pd.read_csv(synthesis_dir / "04_ecology_comparison.csv")
    daily_df = pd.read_csv(synthesis_dir / "04_daily_dynamics.csv")

    rng = np.random.default_rng(SEED)
    with _paper_rc() as (_, t):
        fig = Figure(figsize=(13.4, 7.8), layout="constrained")
        outer = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0])
        left = outer[0].subgridspec(1, 2, width_ratios=[1.15, 3.85], wspace=0.06)
        right = outer[1].subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.14)

        ax_un = fig.add_subplot(left[0])
        ax_sc = fig.add_subplot(left[1], sharey=ax_un)
        ax_ec = fig.add_subplot(right[0])
        ax_dy = fig.add_subplot(right[1])

        unscored = role_df.loc[~role_df["eligible"]].copy()
        scored = role_df.loc[role_df["eligible"]].copy()

        def y_pos(partners: pd.Series) -> np.ndarray:
            return np.log1p(partners.to_numpy(dtype=float))

        un_lit = unscored.loc[unscored["lit_sig_partners"].gt(0)]
        un_new = unscored.loc[unscored["gained_in_jev095"]]
        un_lost_n = int(unscored["lost_in_jev095"].sum())
        un_base_n = int((unscored["lit_sig_partners"].eq(0) & unscored["jev_sig_partners"].eq(0)).sum())
        if len(un_lit):
            jx = rng.uniform(-0.26, 0.26, size=len(un_lit))
            colors = np.where(un_lit["lit_cross_text_partners"].gt(0), C_BLUE, C_GRAY)
            ax_un.scatter(jx, y_pos(un_lit["lit_sig_partners"]), s=26, c=colors, alpha=0.84, zorder=3)
        if len(un_new):
            jx_new = rng.uniform(-0.26, 0.26, size=len(un_new))
            ax_un.scatter(
                jx_new, y_pos(un_new["jev_sig_partners"]), s=34, facecolors="none", edgecolors=C_OCHRE, linewidths=1.2, marker="^", zorder=4
            )
        ax_un.axhline(np.log1p(0.5), color="#888888", linestyle="--", linewidth=0.9)
        ax_un.text(
            0.0,
            0.06,
            t(f"两图均无边\n{un_base_n:,}", f"Neither graph\n{un_base_n:,}"),
            ha="center",
            va="center",
            fontsize=7.8,
            color=C_SLATE,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f4f6f7", "edgecolor": "#d0d7de"},
        )
        ax_un.text(
            0.0,
            np.log1p(12.8),
            t(f"字面 {len(un_lit)}\n新增 {len(un_new)} / 退出 {un_lost_n}", f"Literal {len(un_lit)}\n+{len(un_new)} / -{un_lost_n}"),
            ha="center",
            va="top",
            fontsize=7.8,
            color="#2c3e50",
        )
        ax_un.set_xlim(-0.55, 0.55)
        ax_un.set_xticks([0.0], [t("未评分\n(<5时刻)", "Unscored\n(<5 times)")])
        yticks = [0, 1, 2, 3, 5, 8, 13]
        ax_un.set_yticks(np.log1p(yticks), [str(v) for v in yticks])
        ax_un.set_ylim(-0.22, np.log1p(16))
        ax_un.set_ylabel(t("60 分钟 BiCM 显著共发伙伴数 (log1p 轴)", "Significant BiCM partners (60m, log1p scale)"))
        ax_un.set_title(t("A1  侧栏", "A1  Sidebar"))

        sc_uncoord = scored.loc[scored["lit_sig_partners"].eq(0) & ~scored["gained_in_jev095"]]
        if len(sc_uncoord):
            jy = rng.uniform(-0.14, 0.14, size=len(sc_uncoord))
            c_un = np.where(sc_uncoord["if_percentile"].ge(95.0), "#c97a63", "#cbd5e1")
            ax_sc.scatter(sc_uncoord["if_percentile"], jy, s=8, c=c_un, alpha=0.35, zorder=1)
        sc_lit = scored.loc[scored["lit_sig_partners"].gt(0)]
        if len(sc_lit):
            c_lit = np.where(sc_lit["lit_cross_text_partners"].gt(0), C_BLUE, C_GRAY)
            ax_sc.scatter(sc_lit["if_percentile"], y_pos(sc_lit["lit_sig_partners"]), s=30, c=c_lit, alpha=0.86, zorder=3)
        sc_new = scored.loc[scored["gained_in_jev095"]]
        if len(sc_new):
            ax_sc.scatter(
                sc_new["if_percentile"], y_pos(sc_new["jev_sig_partners"]), s=38, facecolors="none", edgecolors=C_OCHRE, linewidths=1.25, marker="^", zorder=4
            )
        ax_sc.axhline(np.log1p(0.5), color="#888888", linestyle="--", linewidth=0.9)
        ax_sc.axvline(50.0, color="#b0b8c1", linestyle=":", linewidth=0.9)
        ax_sc.axvline(95.0, color=C_TERRA, linestyle="--", linewidth=1.0)
        ax_sc.set_xlim(-2, 107)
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

        top_y = np.log1p(13.8)
        ax_sc.text(24.0, top_y, t(f"<P50 共发\n字面 {n_lt50_lit} | 归并 {n_lt50_jev}", f"<P50\nLit {n_lt50_lit} | Jev {n_lt50_jev}"), ha="center", va="top", fontsize=7.8, color=C_BLUE)
        ax_sc.text(72.0, top_y, t(f"P50–95 共发\n字面 {n_50_95_lit} | 归并 {n_50_95_jev}", f"P50-95\nLit {n_50_95_lit} | Jev {n_50_95_jev}"), ha="center", va="top", fontsize=7.8, color=C_BLUE)
        ax_sc.text(96.0, top_y, t(f"≥P95\n{n_ge95_lit} | {n_ge95_jev}", f">=P95\n{n_ge95_lit} | {n_ge95_jev}"), ha="left", va="top", fontsize=7.8, color=C_TERRA)
        ax_sc.text(94.0, 0.24, t(f"仅单号≥P95: {n_hi_uncoord}", f"IF>=P95 only: {n_hi_uncoord}"), ha="right", va="bottom", fontsize=7.5, color=C_TERRA)
        ax_sc.set_xlabel(t(f"个体组内孤立森林百分位（已评分 {len(scored):,} 个昵称）", f"Within-group Isolation Forest percentile (N = {len(scored):,})"))
        ax_sc.set_title(t("A2  个体行为分位与显著共发伙伴数", "A2  Individual percentile and significant partners"))
        ax_sc.legend(
            handles=[
                Line2D([], [], marker="o", color="w", markerfacecolor=C_BLUE, markersize=6, label=t("字面跨文案共发", "Literal cross-text")),
                Line2D([], [], marker="o", color="w", markerfacecolor=C_GRAY, markersize=6, label=t("字面单文案复发", "Literal single-text")),
                Line2D([], [], marker="^", color="w", markeredgecolor=C_OCHRE, markerfacecolor="none", markersize=6.5, label=t("同稿归并新增节点", "Added after script merge")),
            ],
            loc="center left",
            bbox_to_anchor=(0.02, 0.56),
            framealpha=0.92,
        )

        sub_ec = ecology_comp.loc[ecology_comp["text_scope"].eq("narrative_only")].set_index(["subset", "axis"])
        series_specs = [
            ("random_baseline", t("随机基线", "Random baseline"), C_SLATE),
            ("coord_witness_literal", t("字面共发", "Literal witness"), C_BLUE),
            ("coord_witness_jev095", t("归并共发", "Merged witness"), C_OCHRE),
            ("high_share", t("同档高分享", "High-share tail"), C_TERRA),
        ]
        axes_order = ["controversy", "mourning", "commerce"]
        x = np.arange(len(axes_order), dtype=float)
        width = 0.19
        offsets = np.linspace(-1.5 * width, 1.5 * width, len(series_specs))

        for offset, (subset_key, label, color) in zip(offsets, series_specs, strict=True):
            part = sub_ec.loc[subset_key].reindex(axes_order)
            vals = part["present_pct"].to_numpy(dtype=float)
            n = int(part["n_posts"].iloc[0])
            ax_ec.bar(x + offset, vals if n else np.full_like(vals, np.nan), width=width, label=f"{label} (n={n})", color=color, alpha=0.88)
            ax_ec.scatter(
                x + offset, part["unique_present_pct"], s=20, marker="o", facecolors="white", edgecolors="#1a202c", linewidths=0.95, zorder=3
            )
            if subset_key == "coord_witness_literal":
                val = part.at["commerce", "present_without_top_body_pct"]
                if pd.notna(val):
                    ax_ec.scatter(x[axes_order.index("commerce")] + offset, val, marker="x", color="#1a202c", s=26, zorder=4)
                    ax_ec.annotate(
                        t(f"去最大促销模板 {val:.2f}%", f"Without top promo: {val:.2f}%"),
                        (x[-1] + offset, float(val)),
                        xytext=(-14, 13),
                        textcoords="offset points",
                        ha="right",
                        fontsize=7.3,
                        arrowprops={"arrowstyle": "-", "lw": 0.75},
                    )
        ax_ec.grid(axis="y", color="#e2e8f0", linewidth=0.6, alpha=0.7)
        ax_ec.set_xticks(x, [t(*AXIS_LABELS[a]) for a in axes_order])
        ax_ec.set_ylim(0, 16.5)
        ax_ec.set_ylabel(t("Jev 判为具备该功能的比例 (%)", "Jev 'present' rate (%)"))
        ax_ec.set_title(t("B  叙事帖内容构成：柱为按帖，空心圆为按稿", "B  Narrative posts: bars per post, circles per script"))
        ax_ec.legend(ncol=2, loc="upper right", framealpha=0.92)

        days_idx = np.arange(len(daily_df))
        day_labels = [str(d)[5:] for d in daily_df["day"]]
        ax_vol = ax_dy.twinx()
        ax_vol.spines["top"].set_visible(False)
        ax_vol.bar(days_idx, daily_df["total_posts"] / 1000.0, color=C_WASH, alpha=0.6, width=0.72)
        ax_vol.set_ylabel(t("全库日发帖 (千条)", "Total posts (k)"), color="#6c7a89", fontsize=8.3)
        ax_vol.tick_params(axis="y", labelcolor="#6c7a89", labelsize=7.8)
        ax_dy.set_zorder(ax_vol.get_zorder() + 1)
        ax_dy.patch.set_visible(False)

        ax_dy.plot(days_idx, daily_df["high_share_share_pct"], "o-", markersize=3.2, color=C_TERRA, linewidth=1.45, label=t("同档高分享帖", "High-share posts"))
        ax_dy.plot(days_idx, daily_df["coord_jev_share_pct"], "s-", markersize=3.6, color=C_OCHRE, linewidth=1.25, label=t("归并共发见证帖", "Merged witness posts"))
        ax_dy.plot(days_idx, daily_df["coord_lit_share_pct"], "--", color=C_BLUE, linewidth=1.2, label=t("字面共发见证帖", "Literal witness posts"))

        for milestone in ("02-25", "03-03", "03-08"):
            if milestone in day_labels:
                ax_dy.axvline(day_labels.index(milestone), color=C_GRAY, linestyle=":", linewidth=0.85)

        tick_idx = list(range(0, len(day_labels), 2))
        ax_dy.set_xticks(tick_idx, [day_labels[i] for i in tick_idx])
        ax_dy.set_xlabel(t("发帖日期", "Publication date"))
        ax_dy.set_ylabel(t("同日发布帖的未触顶累计分享占比 (%)", "% of uncapped shares by pub date"))
        ax_dy.set_title(t("C  按发帖日汇总的发帖量与累计分享占比", "C  Post volume and cumulative shares by publication date"))
        ax_dy.legend(loc="upper right", framealpha=0.92)

        return _save_dual(fig, fig_dir, "fig5_role_and_ecology")


def render_lite_fig4_role_and_content(synthesis_dir: Path, fig_dir: Path) -> list[Path]:
    """精炼版论文图 4：仅保留单号分位×共发伙伴平面（左）与三组核心叙事帖内容构成对比（右）。"""
    from .synthesis_figures import AXIS_LABELS

    role_df = pd.read_parquet(synthesis_dir / "04_role_synthesis.parquet")
    ecology_comp = pd.read_csv(synthesis_dir / "04_ecology_comparison.csv")
    rng = np.random.default_rng(SEED)

    with _paper_rc() as (_, t):
        fig = Figure(figsize=(13.0, 5.5), layout="constrained")
        outer = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0])
        left = outer[0].subgridspec(1, 2, width_ratios=[1.15, 3.85], wspace=0.06)

        ax_un = fig.add_subplot(left[0])
        ax_sc = fig.add_subplot(left[1], sharey=ax_un)
        ax_ec = fig.add_subplot(outer[1])

        unscored = role_df.loc[~role_df["eligible"]].copy()
        scored = role_df.loc[role_df["eligible"]].copy()

        def y_pos(partners: pd.Series) -> np.ndarray:
            return np.log1p(partners.to_numpy(dtype=float))

        un_lit = unscored.loc[unscored["lit_sig_partners"].gt(0)]
        un_new = unscored.loc[unscored["gained_in_jev095"]]
        un_lost_n = int(unscored["lost_in_jev095"].sum())
        un_base_n = int((unscored["lit_sig_partners"].eq(0) & unscored["jev_sig_partners"].eq(0)).sum())
        if len(un_lit):
            jx = rng.uniform(-0.26, 0.26, size=len(un_lit))
            colors = np.where(un_lit["lit_cross_text_partners"].gt(0), C_BLUE, C_GRAY)
            ax_un.scatter(jx, y_pos(un_lit["lit_sig_partners"]), s=26, c=colors, alpha=0.84, zorder=3)
        if len(un_new):
            jx_new = rng.uniform(-0.26, 0.26, size=len(un_new))
            ax_un.scatter(
                jx_new, y_pos(un_new["jev_sig_partners"]), s=34, facecolors="none", edgecolors=C_OCHRE, linewidths=1.2, marker="^", zorder=4
            )
        ax_un.axhline(np.log1p(0.5), color="#888888", linestyle="--", linewidth=0.9)
        ax_un.text(
            0.0,
            0.05,
            t(f"两图均无边\n{un_base_n:,}", f"Neither graph\n{un_base_n:,}"),
            ha="center",
            va="center",
            fontsize=7.8,
            color=C_SLATE,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f4f6f7", "edgecolor": "#d0d7de"},
        )
        ax_un.text(
            0.0,
            np.log1p(12.8),
            t(f"字面 {len(un_lit)}\n新增 {len(un_new)} / 退出 {un_lost_n}", f"Literal {len(un_lit)}\n+{len(un_new)} / -{un_lost_n}"),
            ha="center",
            va="top",
            fontsize=7.8,
            color="#2c3e50",
        )
        ax_un.set_xlim(-0.55, 0.55)
        ax_un.set_xticks([0.0], [t("未评分\n(<5时刻)", "Unscored\n(<5 times)")])
        yticks = [0, 1, 2, 3, 5, 8, 13]
        ax_un.set_yticks(np.log1p(yticks), [str(v) for v in yticks])
        ax_un.set_ylim(-0.22, np.log1p(16))
        ax_un.set_ylabel(t("60 分钟显著共发伙伴数 (log1p 刻度)", "Significant co-posting partners (60m, log1p)"))
        ax_un.set_title(t("A1  侧栏", "A1  Sidebar"))

        sc_uncoord = scored.loc[scored["lit_sig_partners"].eq(0) & ~scored["gained_in_jev095"]]
        if len(sc_uncoord):
            jy = rng.uniform(-0.14, 0.14, size=len(sc_uncoord))
            c_un = np.where(sc_uncoord["if_percentile"].ge(95.0), "#c97a63", "#cbd5e1")
            ax_sc.scatter(sc_uncoord["if_percentile"], jy, s=8, c=c_un, alpha=0.35, zorder=1)
        sc_lit = scored.loc[scored["lit_sig_partners"].gt(0)]
        if len(sc_lit):
            c_lit = np.where(sc_lit["lit_cross_text_partners"].gt(0), C_BLUE, C_GRAY)
            ax_sc.scatter(sc_lit["if_percentile"], y_pos(sc_lit["lit_sig_partners"]), s=30, c=c_lit, alpha=0.86, zorder=3)
        sc_new = scored.loc[scored["gained_in_jev095"]]
        if len(sc_new):
            ax_sc.scatter(
                sc_new["if_percentile"], y_pos(sc_new["jev_sig_partners"]), s=38, facecolors="none", edgecolors=C_OCHRE, linewidths=1.25, marker="^", zorder=4
            )
        ax_sc.axhline(np.log1p(0.5), color="#888888", linestyle="--", linewidth=0.9)
        ax_sc.axvline(50.0, color="#b0b8c1", linestyle=":", linewidth=0.9)
        ax_sc.axvline(95.0, color=C_TERRA, linestyle="--", linewidth=1.0)
        ax_sc.set_xlim(-2, 107)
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

        top_y = np.log1p(13.8)
        ax_sc.text(24.0, top_y, t(f"<P50 共发\n字面 {n_lt50_lit} | 归并 {n_lt50_jev}", f"<P50\nLit {n_lt50_lit} | Merged {n_lt50_jev}"), ha="center", va="top", fontsize=7.8, color=C_BLUE)
        ax_sc.text(72.0, top_y, t(f"P50–95 共发\n字面 {n_50_95_lit} | 归并 {n_50_95_jev}", f"P50-95\nLit {n_50_95_lit} | Merged {n_50_95_jev}"), ha="center", va="top", fontsize=7.8, color=C_BLUE)
        ax_sc.text(96.0, top_y, t(f"≥P95\n{n_ge95_lit} | {n_ge95_jev}", f">=P95\n{n_ge95_lit} | {n_ge95_jev}"), ha="left", va="top", fontsize=7.8, color=C_TERRA)
        ax_sc.text(94.0, 0.24, t(f"仅单号≥P95: {n_hi_uncoord}", f"IF>=P95 only: {n_hi_uncoord}"), ha="right", va="bottom", fontsize=7.5, color=C_TERRA)
        ax_sc.set_xlabel(t(f"单号孤立森林异常百分位（已评分 {len(scored):,} 个昵称）", f"Within-group Isolation Forest percentile (N = {len(scored):,})"))
        ax_sc.set_title(t("A2  单号异常分位与显著共发伙伴数", "A2  Single-account percentile vs. significant partners"))
        ax_sc.legend(
            handles=[
                Line2D([], [], marker="o", color="w", markerfacecolor=C_BLUE, markersize=6, label=t("字面跨文案共发", "Literal cross-text")),
                Line2D([], [], marker="o", color="w", markerfacecolor=C_GRAY, markersize=6, label=t("字面单文案复发", "Literal single-text")),
                Line2D([], [], marker="^", color="w", markeredgecolor=C_OCHRE, markerfacecolor="none", markersize=6.5, label=t("同稿归并新增节点", "Added after script merge")),
            ],
            loc="center left",
            bbox_to_anchor=(0.02, 0.55),
            framealpha=0.92,
        )

        sub_ec = ecology_comp.loc[ecology_comp["text_scope"].eq("narrative_only")].set_index(["subset", "axis"])
        series_specs = [
            ("random_baseline", t("随机基线叙事帖", "Random narrative baseline"), C_SLATE),
            ("coord_witness_literal", t("字面共发见证帖", "Literal co-posting witness"), C_BLUE),
            ("coord_witness_jev095", t("同稿归并见证帖", "Merged co-posting witness"), C_OCHRE),
        ]
        axes_order = ["controversy", "mourning", "commerce"]
        x = np.arange(len(axes_order), dtype=float)
        width = 0.24
        offsets = np.linspace(-width, width, len(series_specs))

        for offset, (subset_key, label, color) in zip(offsets, series_specs, strict=True):
            part = sub_ec.loc[subset_key].reindex(axes_order)
            vals = part["present_pct"].to_numpy(dtype=float)
            n = int(part["n_posts"].iloc[0])
            ax_ec.bar(x + offset, vals if n else np.full_like(vals, np.nan), width=width, label=f"{label} (n={n})", color=color, alpha=0.88)
            ax_ec.scatter(
                x + offset, part["unique_present_pct"], s=24, marker="o", facecolors="white", edgecolors="#1a202c", linewidths=1.0, zorder=3
            )
            if subset_key == "coord_witness_literal":
                val = part.at["commerce", "present_without_top_body_pct"]
                if pd.notna(val):
                    ax_ec.scatter(x[axes_order.index("commerce")] + offset, val, marker="x", color="#1a202c", s=30, zorder=4)
                    ax_ec.annotate(
                        t(f"去掉单篇 42 次促销稿后: {val:.2f}%", f"Without 42-post promo script: {val:.2f}%"),
                        (x[-1] + offset, float(val)),
                        xytext=(-12, 16),
                        textcoords="offset points",
                        ha="right",
                        fontsize=7.6,
                        arrowprops={"arrowstyle": "->", "lw": 0.8},
                    )
        ax_ec.grid(axis="y", color="#e2e8f0", linewidth=0.6, alpha=0.7)
        ax_ec.set_xticks(x, [t(*AXIS_LABELS[a]) for a in axes_order])
        ax_ec.set_ylim(0, 16.5)
        ax_ec.set_ylabel(t("Jev 判为具备该功能的比例 (%)", "Jev 'present' rate (%)"))
        ax_ec.set_title(t("B  叙事帖内容构成：实心柱按帖，空心圆按唯一稿件", "B  Narrative content: bars per post, circles per unique text"))
        ax_ec.legend(loc="upper right", framealpha=0.92)

        return _save_dual(fig, fig_dir, "lite_fig4_role_and_content")


def build_all_paper_figures(
    outputs_dir: Path = OUTPUTS_DIR,
    fig_dir: Path = DEFAULT_PAPER_FIG_DIR,
) -> list[Path]:
    """从已落盘的四阶段实验表一次性导出全套论文级统一矢量配图。"""
    generated: list[Path] = []
    generated.extend(render_fig1_corpus_and_clock(outputs_dir / "foundation", fig_dir))
    generated.extend(render_fig2_temporal_cadence(outputs_dir / "anomaly", fig_dir))
    generated.extend(render_fig3_interaction_tail(outputs_dir / "anomaly", fig_dir))
    generated.extend(render_fig4_coordination_network(outputs_dir / "coordination", outputs_dir / "anomaly", fig_dir))
    generated.extend(render_fig5_role_and_ecology(outputs_dir / "synthesis", fig_dir))
    generated.extend(render_lite_fig4_role_and_content(outputs_dir / "synthesis", fig_dir))
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_PAPER_FIG_DIR)
    args = parser.parse_args()
    paths = build_all_paper_figures(args.outputs_dir, args.fig_dir)
    for p in paths:
        print(p.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
