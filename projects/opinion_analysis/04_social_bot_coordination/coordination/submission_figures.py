"""报告图：账号行为模型与可回查的时间证据。不发布真实昵称或原文。"""

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .behavior import modeling_features
from .shortlist import REVIEW_PERCENTILE

CHAPTER_FIGURES = {
    "method": ("KMeans行为分组.svg", "孤立森林异常分布.svg"),
    "group": ("协同发布时间.svg",),
    "burst": ("同文发布间隔.svg",),
}

TOPICS = {"T02374": "股价与回应", "T04294": "品牌竞争", "T03952": "售罄与市值",
          "T00159": "门店停售", "T04171": "销量对比", "T02296": "双方关系回应"}


def plot_behavior_models(folder: Path, accounts: pd.DataFrame, burst_accounts: set[str]) -> None:
    # 未评分者没有模型坐标。沿用 k4 和 anomaly，不在投影平面上重新拟合两个模型。
    scored = accounts.dropna(subset=["k4", "anomaly", "percentile"])
    z = modeling_features(scored)
    pca = PCA(n_components=2, svd_solver="full")
    points = pca.fit_transform(z)
    fig = Figure(figsize=(7.5, 3.8), layout="constrained")
    ax = fig.subplots()
    styles = [
        (1, "较少、分散", "#247e87", "o"), (2, "多日持续", "#be6825", "^"),
        (3, "短间隔、高复用", "#705497", "s"), (4, "集中复用", "#365c8e", "D"),
    ]
    for k, name, color, marker in styles:
        xy = points[scored["k4"].to_numpy() == k]
        if len(xy):
            ax.scatter(*xy.T, s=22, alpha=.68, color=color, marker=marker,
                       label=f"K{k} {name}（{len(xy)}）")
            center = xy.mean(axis=0)
            ax.scatter(*center, s=85, marker="X", color=color, edgecolors="black", linewidths=.8)
    variance = pca.explained_variance_ratio_
    ax.set_xlabel(f"第一主成分（解释 {variance[0]:.1%} 的特征变异）")
    ax.set_ylabel(f"第二主成分（{variance[1]:.1%}）")
    ax.legend(frameon=False, fontsize=9, ncols=2, loc="lower center", bbox_to_anchor=(.5, 1))
    ax.set_axisbelow(True)
    ax.grid(alpha=.18)
    fig.savefig(folder / CHAPTER_FIGURES["method"][0], metadata={"Date": None})

    score = scored["anomaly"]
    tail = scored["percentile"] >= REVIEW_PERCENTILE
    cutoff = score[tail].min()  # 现行平均秩百分位规则下，第一个实际入围的分数
    fig = Figure(figsize=(7.5, 3.5), layout="constrained")
    ax = fig.subplots()
    # 复核线也是等宽组距的边界，不让同一根柱子横跨线两侧。
    width = (score.max() - score.min()) / 20 or .01
    left = int(np.floor((score.min() - cutoff) / width))
    right = max(1, int(np.ceil((score.max() - cutoff) / width)))
    edges = (cutoff + width * np.arange(left, right + 1)).tolist()
    ax.hist([score[~tail], score[tail]], bins=edges,
            stacked=True, color=["#75a7a2", "#d69149"], edgecolor="white", linewidth=.7,
            label=[f"线下（{int((~tail).sum())} 个）", f"进入下一步复核（{int(tail.sum())} 个）"])
    ax.axvline(cutoff, color="#935019", ls="--", lw=1.3)
    ax.text(cutoff, .70, f" P{REVIEW_PERCENTILE} 复核线\n 原始分 {cutoff:.3f}",
            transform=ax.get_xaxis_transform(), fontsize=9, color="#77421b", va="top")
    chosen = scored.loc[scored["account"].isin(burst_accounts)].sort_values("anomaly")
    for (_, row), height in zip(chosen.iterrows(), np.linspace(.34, .60, len(chosen)), strict=True):
        x = row["anomaly"]
        ax.annotate(f"{row['account']}\nP{row['percentile']:.2f}", (x, 0), xytext=(x, height),
                    textcoords=ax.get_xaxis_transform(), ha="right", fontsize=9,
                    arrowprops={"arrowstyle": "->", "color": "#37465b", "lw": 1})
    ax.set_ylabel("账号数")
    ax.set_xlabel("孤立森林异常分数（−score_samples），越靠右越少见")
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(folder / CHAPTER_FIGURES["method"][1], metadata={"Date": None})


def publish_figures(dest: Path, schedule: pd.DataFrame, bursts: pd.DataFrame, accounts: pd.DataFrame):
    folder = dest / "figures"
    folder.mkdir(exist_ok=True)
    with mpl.rc_context({"font.family": "sans-serif",
                         "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "svg.fonttype": "path", "svg.hashsalt": "course-report"}):
        plot_behavior_models(folder, accounts, set(bursts["account"]))
        first = schedule.groupby("event")["time"].min().sort_values()
        table = schedule.assign(lag=(schedule["time"] - schedule["event"].map(first)).dt.total_seconds())
        matrix = table.pivot(index="event", columns="account", values="lag").reindex(first.index)
        matrix = matrix[matrix.median().sort_values().index]
        subject = table.drop_duplicates("event").set_index("event")["family"].replace(TOPICS)
        fig = Figure(figsize=(8.4, 2.9), layout="constrained")
        ax = fig.subplots()
        palette = mpl.colormaps["Blues"].resampled(128).with_extremes(bad="#f0f0f0")
        ax.imshow(matrix, cmap=palette, aspect="auto", vmin=0)
        ax.set_yticks(range(len(matrix)), [f"{t:%m-%d %H:%M}   {subject[e]}" for e, t in first.items()])
        ax.set_xticks(range(len(matrix.columns)), matrix.columns)
        ax.xaxis.tick_top()
        threshold = np.nanmax(matrix.to_numpy()) * .55
        for i, row in enumerate(matrix.to_numpy()):
            for j, v in enumerate(row):
                ax.text(j, i, "—" if np.isnan(v) else f"{int(v)} 秒", ha="center", va="center",
                        color="white" if v > threshold else "#152f45")
        fig.savefig(folder / "协同发布时间.svg", metadata={"Date": None})

        fig = Figure(figsize=(8.4, 2.9), layout="constrained")
        ax = fig.subplots()
        for _, group in bursts.groupby(["account", "anchor_row"]):
            acct = group["account"].iloc[0]
            intervals = group.sort_values("time")["time"].diff().dt.total_seconds().dropna()
            ax.plot(range(1, len(intervals) + 1), intervals, marker="o", label=f"{acct}（{len(group)} 次发布）")
        ax.axhline(300, lw=.8, color="#777777", ls=":", zorder=0)
        ax.set_xlabel("连续两次同文发布之间的间隔编号")
        ax.set_ylabel("间隔（秒）")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, ncols=2, loc="upper left")
        fig.savefig(folder / "同文发布间隔.svg", metadata={"Date": None})
