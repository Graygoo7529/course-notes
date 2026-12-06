"""论文图 2、3；直接读取计分表与案例见证，不单独实现筛选规则。"""

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.figure import Figure
import numpy as np
import pandas as pd


def figures(it: pd.DataFrame, acc: pd.DataFrame, matched: pd.DataFrame, evidence: pd.DataFrame,
            output: Path) -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei")
                 if f in available), None)
    def t(zh: str, en: str) -> str:
        return zh if font else en
    with mpl.rc_context({"font.family": font or "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.unicode_minus": False}):
        fig = Figure(figsize=(11, 7.5), layout="constrained")
        a, b, c, d = fig.subplots(2, 2).flat
        a.set(title=t("A  同发帖量档、同活跃天数对照", "A  Matched clock groups"),
              ylabel=t("匹配后均值 (%)", "Matched mean (%)"), ylim=(0, 105))
        metrics = ["hour_fraction", "body_reuse", "step_fraction"]
        if len(matched):
            m = matched[matched.group.eq("any")].set_index("feature").reindex(metrics)
            x = np.arange(len(metrics))
            for dx, col, label, color in ((-.18, "case_mean", t("跨日复现 :00 或 :01", "Recurrent :00 or :01"), "#a64b2a"),
                                          (.18, "control_mean", t("未跨日复现", "No recurrence"), "#266782")):
                a.bar(x + dx, 100 * m[col], .36, label=label, color=color)
            a.set_xticks(x, [t("1 小时集中度", "1h share"), t("正文复用", "Body reuse"), t("固定步长", "Step locking")])
            a.legend(fontsize=8)
        s = acc[acc.step_fraction.notna()]
        b.scatter(s.hour_fraction, s.step_fraction, s=12, alpha=.35, color="#266782")
        b.set(title=t(f"B  可估计步长的 {len(s):,} 个账号", f"B  {len(s):,} accounts with measurable cadence"),
              xlabel=t("1 小时集中度", "1h share"), ylabel=t("最长会话内步长命中比例", "Modal-gap share"))
        for ax, kind, label in ((c, "fixed_step", t("C  固定步长案例", "C  Fixed-step example")),
                                (d, "hour_burst", t("D  一小时密集发布案例", "D  Peak-hour example"))):
            rows = evidence[evidence["case"].eq(kind)]
            ax.set(title=label, xlabel=t("相邻间隔序号", "Gap number"), ylabel=t("间隔（秒）", "Gap (seconds)"))
            if not rows.empty:
                gaps = rows.pub_time.drop_duplicates().sort_values().diff().dt.total_seconds().dropna()
                ax.plot(np.arange(1, len(gaps) + 1), gaps, ".-", linewidth=.8, color="#a64b2a")
                ax.set_title(label + " · " + str(rows.account_id.iloc[0]))
        fig.savefig(output / "anomaly_time.svg")

        fig = Figure(figsize=(11, 4.6), layout="constrained")
        a, b = fig.subplots(1, 2)
        valid = it[it.share_tail.notna()]
        # 明示采用 log(1+x)，保留两个坐标轴上的零值。
        a.hexbin(np.log1p(valid.likes), np.log1p(valid.shares), gridsize=55, bins="log",
                 mincnt=1, cmap="Blues")
        high = valid[valid.high_share.fillna(False)]
        a.scatter(np.log1p(high.likes), np.log1p(high.shares), s=6, alpha=.4, color="#ae492c",
                  label=t("同档右尾且分享 ≥20", "Upper tail and shares >=20"))
        a.set(title=t("A  未触顶帖：观测互动量", "A  Observed, uncapped interactions"),
              xlabel="log(1 + likes)", ylabel="log(1 + shares)")
        a.legend(fontsize=8)
        groups = valid.groupby("bin_lower")["shares"]
        q = groups.quantile([.5, .95, .99]).unstack().loc[groups.size().ge(100)]
        for quantile, color in ((.5, "#586166"), (.95, "#266782"), (.99, "#ae492c")):
            b.plot(np.log1p(q.index.astype(float)), np.log1p(q[quantile]), ".-", label=f"P{int(100*quantile)}", color=color)
        b.set(title=t("B  同档分享分布（每档至少 100 帖）", "B  Shares by bin (at least 100 posts)"),
              xlabel=t("log(1 + 点赞分档下界)", "log(1 + like-bin lower bound)"), ylabel="log(1 + shares)")
        b.legend()
        fig.savefig(output / "anomaly_funnel.svg")
