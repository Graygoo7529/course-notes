"""Plot the semantic comparisons from the exported tables only."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .results import TABLES
from .semantic import OUT, PRIMARY

INK, GREY, TEAL, BLUE, RUST = "#152d3b", "#516773", "#007970", "#335f99", "#b35227"


def panel(ax, title, note, grid="x"):
    ax.text(0, 1.22, title, transform=ax.transAxes, fontsize=14, weight="bold")
    ax.text(0, 1.09, note, transform=ax.transAxes, fontsize=10, color=GREY)
    ax.grid(axis=grid, color="#dce5e8", linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)


def overview():
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.8))
    fig.subplots_adjust(left=.135, right=.945, top=.80, bottom=.12, hspace=.8, wspace=.47)
    fig.text(.045, .938, "提速与放权  /  AI 编程讨论中的判断与回应", fontsize=21, weight="bold")
    fig.text(.045, .895, "HACKER NEWS     2025–2026     ·     主样本 60 串     ·     模型判读与对照", color=GREY)

    a, b, c, d = axes.flat
    counts = pd.read_csv(TABLES / "authority.csv", index_col="speed").loc["fast"]
    panel(a, "A   认可提效时，如何谈授权？", f"GPT 主判 · 明确认可提效的 {counts.sum()} 条评论")
    for y, field in enumerate(["auto", "split", "limit", "check", "na"]):
        a.barh(y, counts[field], color=TEAL if field == "check" else "#a0b6c2", height=.55)
        a.text(counts[field] + 4, y, f"{counts[field]}  ({counts[field]/counts.sum():.1%})", va="center")
    a.set_yticks(range(5), ["自动放行", "跨场景混合", "限制委托", "保留人工核验", "未谈授权"])
    a.set_xlim(0, counts.max() * 1.38)
    a.set_xlabel("评论数")

    rows = pd.read_csv(TABLES / "periods.csv")
    series = rows[(rows["view"] == "on_topic") & (rows.frame == "C")].sort_values("period")
    panel(b, "B   人的理解缺口：三种统计口径", "分母为相关评论 · 后两种先在标题组内对讨论串等权", "y")
    for k, color, marker, name in [("pooled", BLUE, "o", "按评论"), ("fixed", TEAL, "s", "固定三组等权"),
                                    ("mix", RUST, "^", "候选构成加权")]:
        b.plot(series.period, series[k], marker=marker, color=color, lw=2, label=name)
        b.text(3.09, series[k].iloc[-1], f"{series[k].iloc[-1]:.2%}", color=color, va="center")
    b.set_xlim(-.1, 3.7)
    b.set_ylim(0, .10)
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    b.legend(loc="upper left", frameon=False, ncols=3, fontsize=9, handlelength=1.6)

    users = pd.read_csv(TABLES / "cohort.csv")
    panel(c, "C   同一批账号的理解缺口表达", "账号等权 · 后两行是同一批账号，末行只比两年均参与的标题组")
    names = []
    for y, (k, label) in enumerate([("shared_topic", "仅同类议题"), ("comparable_all_topics", "所有议题"),
                                     ("shared", "跨年账号")]):
        pair = users[users.group == k].sort_values("year")
        names.append(f"{label}  ({pair.accounts.iloc[0]})")
        c.plot(pair.C, [y, y], c="#a0b6c2", lw=2)
        for row, color, marker, dy in zip(pair.to_dict("records"), [BLUE, TEAL], ["o", "s"], [.18, -.18]):
            value = row["C"]
            c.scatter(value, y, s=54, marker=marker, c=color, zorder=4, label=str(row["year"]) if y == 0 else None)
            c.text(value, y + dy, f"{value:.2%}", color=color, ha="center", va="center", fontsize=10)
    c.set_yticks(range(3), names)
    c.set(xlim=(0, .08), ylim=(-.4, 2.6))
    c.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    c.legend(loc="upper left", frameon=False, ncols=2, fontsize=10, handletextpad=.1)

    effects = pd.read_csv(TABLES / "contrasts.csv")
    panel(d, "D   质疑与赞同的差异", "同串等权 · 点为质疑组减赞同组，线为按串重采样的 95% 区间")
    d.axvline(0, color=GREY, linewidth=1)
    names = []
    for y, row in enumerate(effects[~effects.matched].sort_values(["outcome", "model"], ascending=[True, False]).to_dict("records")):
        name = "再答率" if row["outcome"] == "returned" else "条件补充率"
        names.append(f"{name}  {'GPT' if row['model'] == PRIMARY else 'Jev'}")
        x = 100 * row["difference"]
        color = TEAL if row["outcome"] == "returned" else RUST
        d.plot([100 * row["low"], 100 * row["high"]], [y, y], color=color, lw=2)
        d.scatter(x, y, s=55, color=color, zorder=3)
        d.text(x, y + .2, f"{x:+.1f}", color=color, ha="center", fontsize=10)
    d.set_yticks(range(4), names)
    d.set(xlim=(-32, 32), ylim=(-.4, 3.65), xlabel="差值（百分点）")
    fig.text(.045, .035, "H1 / H2 为上 / 下半年。条件补充率仅在可比较的再答中计算。模型标注的是文本表达，不是实际生产率或认知能力。",
             color=GREY, fontsize=10)
    return fig


def main() -> None:
    with mpl.rc_context({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                         "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": INK,
                         "axes.unicode_minus": False, "svg.fonttype": "path", "svg.hashsalt": "hn"}):
        figure = overview()
        figure.savefig(OUT / "overview.svg", metadata={"Date": None})
        figure.savefig(OUT / "overview.png", dpi=135)
        plt.close(figure)


if __name__ == "__main__":
    main()
