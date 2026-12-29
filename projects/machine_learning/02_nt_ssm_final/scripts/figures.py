"""Render report and review figures from archived CSVs without a plotting runtime."""

import csv
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

RESULTS = Path("results")
FIGURES = Path("report/figures")
DATASETS = {"lastfm": "LastFM", "ml-1m": "MovieLens-1M"}
NAMES = ["单向 SSM", "双向全 1", "共享尺度", "分方向", "分方向与来源"]
INK = "#172f47"
COLORS = ["#526577", "#9367a1", "#ce7218", "#2375a1", "#007e68"]


def read(name: str) -> list[dict]:
    with (RESULTS / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def canvas(title: str, subtitle: str) -> ET.Element:
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1120 590",
                     width="1120", height="590", style="font-family:Arial,Microsoft YaHei,sans-serif")
    ET.SubElement(svg, "title").text = title
    ET.SubElement(svg, "rect", width="1120", height="590", fill="white")
    text(svg, 32, 40, title, 26, bold=True)
    text(svg, 32, 71, subtitle, 17)
    return svg


def text(svg, x, y, label, size=16, align="start", bold=False, color=INK):
    ET.SubElement(svg, "text", x=str(x), y=str(y), fill=color, **{
        "font-size": str(size), "text-anchor": align, "font-weight": "bold" if bold else "normal",
    }).text = str(label)


def line(svg, x1, y1, x2, y2, color="#d7e0e7", width=1):
    ET.SubElement(svg, "line", x1=str(x1), y1=str(y1), x2=str(x2), y2=str(y2),
                  stroke=color, **{"stroke-width": str(width)})


def save(svg, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    ET.indent(svg)
    ET.ElementTree(svg).write(FIGURES / name, encoding="utf-8", xml_declaration=True)


def performance():
    summary, confirm = read("summary"), read("confirm")
    svg = canvas("五种训练目标在测试集上的表现", "圆点为三个独立种子，竖线及右侧数值为均值。横轴截取 0.10–0.40，越靠右越好。")
    for col, metric in enumerate(("ndcg20", "recall20")):
        start = 248 + col * 432
        text(svg, start, 110, ["NDCG@20", "Recall@20"][col], 19, bold=True)
        for j in range(7):
            x = start + j*53
            line(svg, x, 132, x, 545)
            text(svg, x, 572, f"{.1+.05*j:.2f}", 15, "middle")
        for dataset, name in DATASETS.items():
            y0 = 132 if dataset == "lastfm" else 348
            if not col:
                text(svg, 32, y0 + 10, name, 18, bold=True)
            for idx, group in enumerate("ABCDE"):
                y = y0 + 40 + 35*idx
                if not col:
                    text(svg, 34, y+5, f"{group}    {NAMES[idx]}", 17, bold=True, color=COLORS[idx])
                avg = next(float(r[metric]) for r in summary if (r["dataset"], r["group"]) == (dataset, group))
                points = [float(r[f"test_{metric}"]) for r in confirm
                          if (r["dataset"], r["group"]) == (dataset, group)]
                line(svg, start, y, start+318, y, "#ecf0f3")
                for value, dy in zip(points, (-8, 0, 8), strict=True):
                    if not .10 <= value <= .40:
                        raise ValueError("expand performance plot axis")
                    ET.SubElement(svg, "circle", cx=str(start+(value-.1)*1060), cy=str(y+dy),
                                  r="4", fill=COLORS[idx])
                x = start+(avg-.1)*1060
                line(svg, x, y-13, x, y+13, INK, 1.5)
                text(svg, start+398, y+6, f"{avg:.4f}", 17, "end", True)
    save(svg, "01-test.svg")


def curves():
    data = [r for r in read("curves") if r["seed"] == "42"]
    svg = canvas("验证集 NDCG@20 随训练轮次的变化", "固定展示种子 42。圆点为各组验证最优轮，曲线终点为停止训练的位置；未用测试集选轮。")
    for idx, group in enumerate("ABCDE"):
        x = 40+idx*210
        line(svg, x, 105, x+28, 105, COLORS[idx], 4)
        text(svg, x+36, 111, f"{group}  {NAMES[idx]}", 16)
    for col, (dataset, name) in enumerate(DATASETS.items()):
        start = 86+col*545
        text(svg, start, 153, name, 18, bold=True)
        rows = [r for r in data if r["dataset"] == dataset]
        xmax = 10*((max(int(r["epoch"]) for r in rows)+9)//10)
        for j in range(6):
            y = 516-66*j
            line(svg, start, y, start+438, y)
            text(svg, start-12, y+5, f"{.1+j*.025:.3f}", 15, "end")
            text(svg, start+438*j/5, 542, int(xmax*j/5), 15, "middle")
        text(svg, start+219, 573, "训练轮次", 16, "middle")
        for idx, group in enumerate("ABCDE"):
            series = [(int(r["epoch"]), float(r["valid_ndcg20"])) for r in rows if r["group"] == group]
            if not all(.1 <= v <= .225 for _, v in series):
                raise ValueError("expand validation plot axis")
            pts = [(start+438*epoch/xmax, 516-2640*(v-.1)) for epoch, v in series]
            ET.SubElement(svg, "polyline", points=" ".join(f"{x:.2f},{y:.2f}" for x, y in pts),
                          stroke=COLORS[idx], fill="none", **{"stroke-width": "2.5"})
            x, y = min(pts, key=lambda p: p[1])
            ET.SubElement(svg, "circle", cx=str(x), cy=str(y), r="5", fill=COLORS[idx], stroke="white")
    save(svg, "02-validation.svg")


def matched_candidates():
    """E and D at the same pair of direction means, before selecting a winner."""
    rows = read("screen")
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1120 364",
                     width="1120", height="364", style="font-family:Arial,Microsoft YaHei,sans-serif")
    ET.SubElement(svg, "title").text = "相同方向均值下，E 减 D 的验证 NDCG@20 峰值差"
    text(svg, 14, 26, "验证 NDCG@20 差值（E − D）", 21, bold=True)
    zero, scale = 135, 1030
    for tick in (.08, .04, 0., -.04, -.08, -.12):
        y = zero - tick*scale
        line(svg, 92, y, 1110, y, INK if not tick else "#d7e0e7", 2 if not tick else 1)
        label = f"{tick:+.2f}".replace("-", "−") if tick else "0"
        text(svg, 80, y+7, label, 20, "end")
    text(svg, 80, 304, "候选对", 18, "end", bold=True)
    text(svg, 80, 330, "方向均值", 16, "end", color="#445767")
    text(svg, 80, 353, "来源半差", 16, "end", color="#445767")
    by_ds = {ds: {(r["group"], int(r["candidate"])): r for r in rows if r["dataset"] == ds}
             for ds in DATASETS}
    for n in range(1, 9):
        cx = 92 + (n-.5)*127
        weights = json.loads(by_ds["lastfm"]["E", n]["alpha"])
        a1, a2 = (weights[0] + weights[1]) / 2, (weights[2] + weights[3]) / 2
        d1, d2 = (weights[0] - weights[1]) / 2, (weights[2] - weights[3]) / 2
        if not math.isclose(weights[0], a1 + d1) or not math.isclose(weights[2], a2 + d2):
            raise ValueError(f"unexpected E parameterization: {n}")
        text(svg, cx, 304, n, 20, "middle", bold=True)
        text(svg, cx, 330, f"{a1:.1f}, {a2:.1f}", 17, "middle", color="#2c3e50")
        text(svg, cx, 353, f"{d1:+.1f}, {d2:+.1f}".replace("-", "−"), 16, "middle", color="#546574")
    for j, (ds, name) in enumerate(DATASETS.items()):
        color = ("#265786", "#bb6323")[j]
        lx = 646 + j*188
        line(svg, lx, 18, lx+27, 18, color, 14)
        text(svg, lx+39, 26, name, 21, color=color, bold=True)
        pairs = by_ds[ds]
        for n in range(1, 9):
            d, e = pairs["D", n], pairs["E", n]
            weights = json.loads(e["alpha"])
            means = [sum(weights[:2])/2]*2 + [sum(weights[2:])/2]*2
            if d["seed"] != e["seed"] or not all(
                math.isclose(a, b) for a, b in zip(json.loads(d["alpha"]), means, strict=True)
            ):
                raise ValueError(f"unmatched candidates: {ds} {n}")
            delta = float(e["valid_ndcg20"]) - float(d["valid_ndcg20"])
            if not -.14 <= delta <= .08:
                raise ValueError("expand paired validation axis")
            x = 92+(n-.5)*127+(j-.5)*45
            line(svg, x, zero, x, zero-scale*delta, color, 34)
    save(svg, "04-matched.svg")


def confirmation_convergence():
    """Three confirmation seeds of C, D, E against the 40-epoch screening horizon."""
    rows = [r for r in read("curves") if r["group"] in ("C", "D", "E")]
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1120 232",
                     width="1120", height="232", style="font-family:Arial,Microsoft YaHei,sans-serif")
    ET.SubElement(svg, "title").text = "确认阶段 C、D、E 三种子的验证 NDCG@20 收敛轨迹与 40 轮筛选上限"
    palette = [("C", "C 共享尺度", "#ce7218"), ("D", "D 分方向", "#265786"), ("E", "E 分方向与来源", "#007e68")]
    for idx, (_, label, color) in enumerate(palette):
        lx = 18 + idx * 204
        line(svg, lx, 15, lx+26, 15, color, 3.5)
        ET.SubElement(svg, "circle", cx=str(lx+13), cy="15", r="4.3", fill=color, stroke="white")
        text(svg, lx+34, 21, label, 17.5, bold=True, color=color)
    ET.SubElement(svg, "line", x1="650", y1="15", x2="680", y2="15", stroke="#526577",
                  **{"stroke-width": "2", "stroke-dasharray": "6 4"})
    text(svg, 688, 21, "筛选上限（40 轮）", 17.5, color="#445767")
    text(svg, 882, 21, "同色三线对应三确认种子", 16.5, color="#546574")

    panels = [
        ("lastfm", "(a) LastFM 验证 NDCG@20（轮次）", 76, 440, 100, (0, 20, 40, 60, 80, 100), .12, .215, (.12, .15, .18, .21)),
        ("ml-1m", "(b) MovieLens-1M 验证 NDCG@20（轮次）", 630, 466, 160, (0, 40, 80, 120, 160), .14, .203, (.14, .16, .18, .20)),
    ]
    y_top, y_bot = 62, 202
    for ds, heading, x0, width, xmax, xticks, ymin, ymax, yticks in panels:
        text(svg, x0 - 8, 49, heading, 18, bold=True)
        for yt in yticks:
            y = y_bot - (yt - ymin) / (ymax - ymin) * (y_bot - y_top)
            line(svg, x0 - 6, y, x0 + width, y, "#dce4ea", 1)
            text(svg, x0 - 14, y + 6, f"{yt:.2f}", 16.5, "end", color="#354859")
        for xt in xticks:
            x = x0 + width * xt / xmax
            text(svg, x, 224, xt, 16.5, "middle", color="#354859")
        cut_x = x0 + width * 40 / xmax
        ET.SubElement(svg, "line", x1=f"{cut_x:.2f}", y1=str(y_top), x2=f"{cut_x:.2f}", y2=str(y_bot),
                      stroke="#526577", **{"stroke-width": "1.8", "stroke-dasharray": "6 4"})
        peaks = []
        for group, _, color in palette:
            for seed in ("42", "2026", "3407"):
                series = sorted(
                    ((int(r["epoch"]), float(r["valid_ndcg20"])) for r in rows
                     if (r["dataset"], r["group"], r["seed"]) == (ds, group, seed)),
                    key=lambda item: item[0],
                )
                if not series or not all(ymin <= v <= ymax and ep <= xmax for ep, v in series):
                    raise ValueError(f"curve out of bounds: {ds} {group} {seed}")
                pts = [(x0 + width * ep / xmax, y_bot - (v - ymin) / (ymax - ymin) * (y_bot - y_top))
                       for ep, v in series]
                ET.SubElement(svg, "polyline", points=" ".join(f"{px:.2f},{py:.2f}" for px, py in pts),
                              stroke=color, fill="none", **{"stroke-width": "2.1", "stroke-opacity": "0.82"})
                best_idx = min(range(len(series)), key=lambda i: (-series[i][1], series[i][0]))
                peaks.append((*pts[best_idx], color))
        for px, py, color in peaks:
            ET.SubElement(svg, "circle", cx=f"{px:.2f}", cy=f"{py:.2f}", r="4.3",
                          fill=color, stroke="white", **{"stroke-width": "1.2"})
    save(svg, "07-convergence.svg")


if __name__ == "__main__":
    performance()
    curves()
    matched_candidates()
    confirmation_convergence()
