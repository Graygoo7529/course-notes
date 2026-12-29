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
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1120 330",
                     width="1120", height="330", style="font-family:Arial,Microsoft YaHei,sans-serif")
    ET.SubElement(svg, "title").text = "相同方向均值下，E 减 D 的验证 NDCG@20 峰值差"
    text(svg, 14, 26, "验证 NDCG@20 差值（E − D）", 22, bold=True)
    zero, scale = 135, 1030
    for tick in (.08, .04, 0., -.04, -.08, -.12):
        y = zero - tick*scale
        line(svg, 92, y, 1110, y, INK if not tick else "#d7e0e7", 2 if not tick else 1)
        text(svg, 78, y+7, f"{tick:+.2f}" if tick else "0", 21, "end")
    text(svg, 10, 318, "编号", 21)
    for n in range(1, 9):
        text(svg, 92+(n-.5)*127, 318, n, 22, "middle")
    for j, (ds, name) in enumerate(DATASETS.items()):
        color = ("#265786", "#bb6323")[j]
        lx = 646 + j*188
        line(svg, lx, 18, lx+27, 18, color, 14)
        text(svg, lx+39, 26, name, 22, color=color, bold=True)
        pairs = {(r["group"], int(r["candidate"])): r for r in rows if r["dataset"] == ds}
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


if __name__ == "__main__":
    performance()
    curves()
    matched_candidates()
