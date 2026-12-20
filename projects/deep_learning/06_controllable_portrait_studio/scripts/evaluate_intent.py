"""S4：单份艺术提案、独立读句和修订。本地自拟开发题，不是期末冻结集。"""

import argparse
from collections import Counter
import json
from pathlib import Path

from portrait_studio.commands import compile_request
from portrait_studio.intent import fields, propose, votes
from portrait_studio.text_models import MODELS, QWEN, REVISION


AUTUMN = "我想要一张像秋天傍晚一样安静的画，有一点怀旧，不要太鲜艳，最好让人第一眼看到的是人物，而不是背景。"
CHANGE = "不要紫色，换成偏绿色的，其他不变"
# 色板只是一种作者指定的参考，不把与作者不一致等同于设计错误。
MOODS = {
    "朱红配杏黄": ["想起深秋的枫叶和柿子", "壁炉旁的火焰照暖了画面", "像正午烈日里的石榴花"],
    "靛蓝配湖蓝": ["像月光下结冰的湖", "清晨的海面还有寒意", "寒冬深处的寂静星空"],
    "松绿配薄荷": ["想起竹林深处的凉意", "刚下过一场雨的苔藓和嫩芽", "像春天长满叶子的庭院"],
    "藤紫配杏黄": ["太阳沉到地平线下的晚霞", "黄昏时云层的最后一束光", "像薰衣草田迎着落日"],
    "靛蓝配玫红": ["未来都市的电子招牌", "像深夜迪厅里的激光", "夜幕下闪亮的赛博都市"],
    "珊瑚配米白": ["樱花飘在奶油色的纸上", "淡粉的桃花与晨光", "像柔软的玫瑰花瓣和牛奶"],
}
REQUIRED = [
    ("老胶片的颗粒感，铅笔素描，强化细节", {"style": "pencil", "detail": "sharp"}),
    ("像窗外刚起的雾，层次水彩，简化细节", {"style": "wash", "detail": "soft"}),
    ("彩色漫画，像狂欢节的招贴画，铺满底色", {"style": "comic", "paper": "full"}),
    ("清淡的午后，层次水彩，多留白", {"style": "wash", "paper": "open"}),
    ("记忆里的老街，彩色漫画，明暗柔和", {"style": "comic", "contrast": "soft"}),
    ("铅笔素描，戏剧舞台一般，明暗分明", {"style": "pencil", "contrast": "strong"}),
    ("明快的盛夏，层次水彩，不要太鲜艳", {"style": "wash", "chroma": "muted"}),
    ("彩色漫画，像海边的音乐节，浓彩", {"style": "comic", "chroma": "vivid"}),
    ("像一张褪色的明信片，彩色漫画，突出人物", {"style": "comic", "focus": "portrait"}),
    ("层次水彩，轻松的假期气氛，正常背景", {"style": "wash", "focus": "normal"}),
    ("彩色漫画，像老电影海报，松绿配薄荷", {"style": "comic", "palette": "松绿配薄荷"}),
    ("层次水彩，像薄暮的乡村，靛蓝配湖蓝", {"style": "wash", "palette": "靛蓝配湖蓝"}),
]
STOPS = ["人物不动，画成漫画", "画成素描或者水彩", "水彩，淡彩，浓彩", "漫画，给左边刘海加十笔",
         "背景像海洋，眼睛不要动", "帮我画一张水彩，剪成短发", "层次水彩，网点底", "不要紫色"]
PATCHES = [
    ("暮色水彩", CHANGE, {"palette": "松绿配薄荷"}),
    ("霓虹漫画", "只把配色改成珊瑚配米白", {"palette": "珊瑚配米白"}),
    ("复古彩漫", "改成放射底，其余不变", {"texture": "rays"}),
    ("晨雾素描", "强化细节", {"detail": "sharp"}),
    ("雨林水彩", "颜色淡一点，多留白", {"chroma": "muted", "paper": "open"}),
    ("花信水彩", "突出人物", {"focus": "portrait"}),
]


def study(out: Path, root: Path, device: str) -> None:
    out.mkdir(parents=True, exist_ok=False)
    cases = [("mood", t, {"palette": ref}) for ref, group in MOODS.items() for t in group]
    cases += [("required", t, ref) for t, ref in REQUIRED]
    cases.append(("demo", AUTUMN, {}))
    rows: list[dict] = []
    scores = {mode: Counter() for mode in ("first", "qwen", "bge")}
    for (group, text, expected), opinion in zip(cases, votes([t for _, t, _ in cases], root, device), strict=True):
        result = propose(text, opinions=opinion)
        rows.append(dict(group=group, text=text, expected=expected, votes=opinion, result=result))
        if expected:
            for mode, counts in scores.items():
                counts[group] += int(all(opinion[mode][k] == v for k, v in expected.items()))
        if group == "required":
            design = fields(compile_request(result["command"], 0))
            if not expected.items() <= design.items():
                raise ValueError("明确条件未被保留")
    first = rows[-1]["result"]
    revised = propose(CHANGE, previous=first["command"])
    if revised["changed"] != ["palette"]:
        raise ValueError("修订应当只动色板")
    for previous, text, expected in PATCHES:
        proposal = propose(text, previous=previous)
        base = fields(compile_request(previous, 0))
        if fields(compile_request(proposal["command"], 0)) != base | expected:
            raise ValueError("未点名的条件发生变化")
    stops = [propose(t, models=root, device=device) for t in STOPS]
    if any(s["status"] != "clarify" for s in stops):
        raise ValueError("需要追问的样例误放")
    report = {"models": {QWEN: REVISION, MODELS["bge"][0]: MODELS["bge"][1]},
              "scores": scores, "rows": rows, "revision": revised, "stops": dict(zip(STOPS, stops)),
              "changes": PATCHES}
    (out/"plans.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(scores, first, revised, sep="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--root", type=Path, default=Path("checkpoints"))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = cli.parse_args()
    study(**vars(args))
