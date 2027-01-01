"""One figure for the follow-up checks. The original overview is left untouched."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .figure import BLUE, GREY, INK, RUST, TEAL, panel
from .results import TABLES
from .supplement import OUT


def overview():
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.8))
    fig.subplots_adjust(left=.135, right=.945, top=.80, bottom=.12, hspace=.8, wspace=.47)
    fig.text(.045, .938, "提速与放权  /  讨论场景、参与选择与再答", fontsize=21, weight="bold")
    fig.text(.045, .895, "HACKER NEWS     ·     A–C  补齐 2026 年下半年智能体标题组     /     D  原 60 串内的配对检验", color=GREY)
    a, b, c, d = axes.flat
    panel(a, "A   理解缺口的表达随口径而变", "串内分母为相关评论 · 末期实心点为补样后，空心点为原估计", "y")
    series = pd.read_csv(TABLES / "periods.csv").query("view == 'on_topic' and frame == 'C'").sort_values("period")
    extra = pd.read_csv(OUT / "reweight.csv").query("pool == 'expanded' and frame == 'C'").iloc[0]
    for k, color, name in [("fixed", TEAL, "固定三组等权"), ("mix", RUST, "候选构成加权")]:
        points = [*series[k].iloc[:-1], extra[k]]
        a.plot(range(4), points, marker="o", color=color, lw=2, label=name)
        a.plot([3, 3], [series[k].iloc[-1], points[-1]], ls=":", color=color)
        a.scatter(3, series[k].iloc[-1], facecolor="white", edgecolor=color, zorder=4)
        a.text(3.12, points[-1], f"{points[-1]:.2%}", va="center", color=color)
    a.set(xticks=range(4), xticklabels=series.period, xlim=(-.1, 3.7), ylim=(0, .067))
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.legend(loc="upper left", ncols=2, frameon=False, fontsize=10)

    panel(b, "B   哪些场景更常谈及把控？", "同一时期、同一标题组 · 点为逐串计算后等权平均的比例")
    genres = pd.read_csv(OUT / "genres.csv").query("grouping == 'product_title'")
    for record in genres.to_dict("records"):
        label, color, sign = ("产品展示", BLUE, -1) if record["product"] else ("其他讨论", TEAL, 1)
        x = [record[f"{k}_thread_mean"] for k in ("C", "T", "R", "H")]
        y = [i + .12 * sign for i in range(4)]
        b.scatter(x, y, label=f"{label}（{record['threads']} 串）", s=38, color=color)
        for pos, height in zip(x, y):
            b.text(pos + .007, height, f"{pos:.2%}", va="center", color=color, fontsize=9)
    b.set_yticks(range(4), ["理解缺口", "技术债", "审查负担", "人类核验或接管"])
    b.set(xlim=(-.005, .215), ylim=(-.55, 4.1), xticks=[0, .05, .10, .15, .20])
    b.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    b.legend(loc="upper left", ncols=2, frameon=False, fontsize=9)

    panel(c, "C   跨季参与是否偏向同类帖子？", "跨季同类概率 · 灰线为分层置换的中央 95% 范围，菱形为实测")
    nulls = pd.read_csv(OUT / "permutations.csv").set_index("grouping")
    names = []
    for y, (key, label) in enumerate([("prefix", "仅 HN 前缀"), ("related", "仅相关评论"), ("product_title", "产品展示分组")]):
        row = nulls.loc[key]
        names.append(f"{label} ({int(row.accounts)})")
        c.plot([row.lo, row.hi], [y, y], lw=4, color="#afc1cb")
        c.scatter(row.expected, y, color=GREY, s=42, zorder=3)
        c.scatter(row.observed, y, color=TEAL, marker="D", s=48, zorder=3)
        c.text(row.expected, y - .24, f"{row.expected:.1%}", color=GREY, ha="center", fontsize=10)
        c.text(row.observed, y + .16, f"{row.observed:.1%}", color=TEAL, ha="center", fontsize=10)
    c.set_yticks(range(3), names)
    c.set(xlim=(.385, .765), ylim=(-.5, 2.6))
    c.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))

    panel(d, "D   回应立场能否帮助判断谁会获答？", "整串留出 · 每对回复仅一条获答，纵轴列出立场判读来源")
    ranking = pd.read_csv(OUT / "ranking.csv").set_index("source")
    for y, source in enumerate(["agreement", "jev-1.16.0", "gpt-6-sol"]):
        values = ranking.loc[source]
        d.plot([values.baseline_hit, values.stance_hit], [y, y], color="#afc1cb", lw=2)
        for key, label, color, dy in [("baseline_hit", "长度、问号与时差", BLUE, -.25),
                                      ("stance_hit", "再加回应立场", TEAL, .14)]:
            d.scatter(values[key], y, s=44, color=color, label=label if not y else None, zorder=3)
            d.text(values[key], y + dy, f"{values[key]:.1%}", ha="center", color=color, fontsize=10)
    d.set_yticks(range(3), ["两者同判", "Jev", "GPT"])
    d.set(xlim=(.49, .78), ylim=(-.56, 2.88), xlabel="配对排序命中率（首评等权）")
    d.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    d.legend(loc="upper left", frameon=False, ncols=2, fontsize=9)
    fig.text(.045, .036, "H1 / H2 为上 / 下半年。B、C 仅比较末期 53 个智能体讨论串。C 的括号内为跨季账号数。D 衡量排序能力，不是立场标签的准确率。",
             color=GREY, fontsize=10)
    return fig


def main() -> None:
    with mpl.rc_context({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                         "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": INK,
                         "axes.unicode_minus": False, "svg.fonttype": "path", "svg.hashsalt": "hn"}):
        fig = overview()
        fig.savefig(OUT / "overview.svg", metadata={"Date": None})
        fig.savefig(OUT / "overview.png", dpi=135)
        plt.close(fig)


if __name__ == "__main__":
    main()
