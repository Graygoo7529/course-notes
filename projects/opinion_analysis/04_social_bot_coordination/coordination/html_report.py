"""将核读稿、证据白名单和交互控件编译成一份无需联网的 HTML。"""

import base64
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import hashlib
from html import escape
from itertools import groupby
import json
from pathlib import Path
import re
from string import Template

from markdown import markdown
import pandas as pd

from .audit import TEXT
from .submission_figures import CHAPTER_FIGURES, TOPICS

WEB = Path(__file__).with_name("web")
TITLES = {**TOPICS, "首行36173": "舆论漩涡与饮用水", "首行80430": "产品包装争议"}


@dataclass(frozen=True)
class Witness:
    row: int
    account: str
    time: datetime
    topic: str
    event: str  # 共发事件 ID；单号重发则为批次 ID
    kind: str
    original: str
    body: str


def load_witnesses(evidence: Path, posts_path: Path, schedule: pd.DataFrame) -> list[Witness]:
    rows = pd.read_csv(evidence)
    ids = rows["Sheet1原行"].tolist()
    if not rows["Sheet1原行"].is_unique:
        raise ValueError("证据表出现重复原行")
    # 不读取真实昵称、其他候选或工作簿其他字段。只取已通过证据摘要校验的原行。
    source = pd.read_parquet(posts_path, columns=["excel_row", "account", "time", TEXT, "body"],
                             filters=[("excel_row", "in", ids)]).set_index("excel_row")
    if not source.index.is_unique or set(source.index) != set(ids):
        raise ValueError("原帖与白名单行不对应")
    events = schedule.set_index("excel_row")["event"].to_dict()
    records = []
    for kind, account, topic, time, row in rows.itertuples(index=False, name=None):
        item = source.loc[row]
        moment = datetime.fromisoformat(time)
        if (not re.fullmatch(r"U[0-9]{5}", account) or account != item["account"]
                or moment != item["time"]):
            raise ValueError(f"Sheet1 第 {row} 行的代号或时间与证据不符")
        if (kind == "跨账号协同分发") != (row in events):
            raise ValueError(f"Sheet1 第 {row} 行的事件来源不符")
        records.append(Witness(row, account, moment, topic,
                               events.get(row, topic), kind, item[TEXT], item["body"]))
    return sorted(records, key=lambda r: (r.time, r.row))


def original_text_digest(records: list[Witness]) -> str:
    data = sorted((r.row, r.original, r.body) for r in records)
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def event_groups(records: list[Witness]) -> list[list[Witness]]:
    joint = [r for r in records if r.kind == "跨账号协同分发"]
    groups = [sorted(g, key=lambda r: (r.time, r.row)) for _, g in
              groupby(sorted(joint, key=lambda r: r.event), key=lambda r: r.event)]
    return sorted(groups, key=lambda g: g[0].time)


def event_matrix(groups: list[list[Witness]]) -> str:
    # 按本次完整四人案例的先后次序排列表头；时间差始终按当前行组内首发计算。
    columns = [r.account for r in max(groups, key=len)]
    columns.extend(sorted({r.account for g in groups for r in g} - set(columns)))
    heads = "".join(f"<th scope='col'>{escape(a)}</th>" for a in columns)
    lines = []
    for group in groups:
        first = group[0]
        by_account = {r.account: r for r in group}
        title = escape(TITLES[first.topic])
        cells = []
        for a in columns:
            if a not in by_account:
                cells.append("<td class='absent' aria-label='没有该账号的见证'>—</td>")
                continue
            r = by_account[a]
            lag = int((r.time - first.time).total_seconds())
            band = sum(lag >= t for t in (1, 60, 120, 180))
            cells.append(f"<td><a class='lag band-{band}' href='#post-{r.row}' "
                         f"aria-label='{title}，{escape(a)}，延迟 {lag} 秒，查看第 {r.row} 行'>{lag} 秒</a></td>")
        lines.append(f"<tr><th scope='row'><span>{first.time:%m-%d %H:%M}</span>{title}</th>"
                     + "".join(cells) + "</tr>")
    return ("<figure class='matrix'><div class='figure-heading'><b>共同发布的先后次序</b>"
            "<span>事件 × 账号 · 单位：秒</span></div><div class='table-scroll'><table>"
            "<thead><tr><th scope='col'>日期 / 文案</th>" + heads + "</tr></thead><tbody>"
            + "".join(lines) + "</tbody></table></div><figcaption>每行重新计时。0 秒为组内首发，"
            "“—”表示该次没有此账号的见证。选择一个秒数，可查看对应原帖。</figcaption></figure>")


def opening_case(group: list[Witness]) -> str:
    first, last = group[0], group[-1]
    span = int((last.time - first.time).total_seconds())
    moments = "".join(f"<li><time>{r.time:%H:%M:%S}</time><b>{escape(r.account)}</b></li>" for r in group)
    return (f"<aside class='opening-case'><div class='kicker'>观察手记 · {first.time:%m / %d}</div>"
            f"<h2>围绕「{escape(TITLES[first.topic])}」的 <em>{span}</em> 秒</h2>"
            f"<ol>{moments}</ol><a href='#post-{first.row}'>读第一条原帖 <span aria-hidden='true'>↗</span></a></aside>")


def archive(records: list[Witness]) -> str:
    def options(values):
        return "".join(f"<option value='{escape(value)}'>{escape(label)}</option>" for value, label in values)

    accounts = sorted({r.account for r in records})
    topics = dict.fromkeys(r.topic for r in records)
    controls = (f"<form id='filters' hidden><label>搜索正文或原行号<input id='query' type='search' "
                "placeholder='如：停售、54836' autocomplete='off'></label>"
                "<label>账号<select id='account'><option value=''>全部账号</option>"
                f"{options((a, a) for a in accounts)}</select></label>"
                "<label>文案 / 批次<select id='topic'><option value=''>全部文案</option>"
                f"{options((t, TITLES[t]) for t in topics)}</select></label>"
                "<button type='reset'>重置</button></form>")
    cards = []
    for r in records:
        cards.append(
            f"<details class='post' id='post-{r.row}' data-account='{escape(r.account)}' data-topic='{escape(r.topic)}'>"
            f"<summary><span class='post-id'>{escape(r.account)}</span><span class='post-title'>{escape(TITLES[r.topic])}</span>"
            f"<time>{r.time:%Y-%m-%d %H:%M:%S}</time><span class='row-id'>行 {r.row}</span></summary>"
            f"<div class='post-body'><span class='tag'>{escape(r.kind)}</span><h4>原帖文案 · 简介原字段</h4>"
            f"<blockquote>{escape(r.original)}</blockquote><details class='normalized'>"
            f"<summary>对照：用于匹配的正文</summary><p>{escape(r.body)}</p></details></div></details>")
    return (controls + f"<p id='result-count' role='status' aria-live='polite'>共 {len(records)} 条发布记录</p>"
            + "<div id='posts'>" + "".join(cards) + "</div><button id='more' type='button' hidden>再看 8 条</button>")


def chapter_html(name: str, text: str, groups: list[list[Witness]], dest: Path) -> str:
    # 每张图独占一个 Markdown 段落。先核对章节白名单，再嵌入图，成品不依赖本地路径。
    parts = re.split(r"^!\[([^\]\n]+)\]\(figures/([^/)\n]+\.svg)\)$", text, flags=re.MULTILINE)
    if tuple(parts[2::3]) != CHAPTER_FIGURES.get(name, ()):
        raise ValueError(f"{name} 章节的图与已审核图位不一致")
    chunks = []
    for i in range(0, len(parts), 3):
        chunks.append(markdown(parts[i], extensions=["md_in_html", "tables"]))
        if i + 2 < len(parts):
            caption, filename = parts[i+1:i+3]
            if name == "group":
                chunks.append(event_matrix(groups))
            else:
                uri = base64.b64encode((dest / "figures" / filename).read_bytes()).decode("ascii")
                caption = escape(caption)
                chunks.append(f'<figure><img src="data:image/svg+xml;base64,{uri}" alt="{caption}">'
                              f'<figcaption>{caption}</figcaption></figure>')
    return "\n".join(chunks)


def render(article: str, records: list[Witness], dest: Path) -> None:
    stamp = f"<!-- reviewed-posts:{original_text_digest(records)} -->"
    if stamp not in article:
        raise ValueError("拟展示的原帖与已核读快照不符，请复查原文及匿名化后再发布")
    parts = re.split(r"^<!-- chapter:(\w+) -->\s*$", article.replace(stamp, ""), flags=re.MULTILINE)
    expected = ["overview", "method", "group", "burst", "conclusion"]
    if parts[1::2] != expected:
        raise ValueError("报告章节与交互版式不对应")
    chapters = dict(zip(parts[1::2], parts[2::2], strict=True))
    groups = event_groups(records)
    example = next(g for g in groups if g[0].topic == "T00159")
    body = {name: chapter_html(name, text, groups, dest) for name, text in chapters.items()}
    batches = Counter(r.account for r in records if r.kind == "单账号批量重发")
    buttons = "".join(f"<a class='filter-link' data-pick='{acct}' href='#library'>查看 {acct} 的 {n} 条原帖 ↓</a>"
                      for acct, n in sorted(batches.items()))
    page = Template((WEB / "layout.html").read_text("utf-8")).substitute(
        **body, opening=opening_case(example), burst_links=buttons, library=archive(records),
        css=(WEB / "report.css").read_text("utf-8"), js=(WEB / "report.js").read_text("utf-8"))
    (dest / "课程作业报告.html").write_text(page, "utf-8")
