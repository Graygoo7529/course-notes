"""整体创作提案。语言模型只给选项排序；可执行命令必须通过本地编译，不写作品。"""

from pathlib import Path
import re

import numpy as np

from .art import Direction, LOOKS, OPTIONS, PIGMENTS, STYLES, TERMS, catalog, label, medium
from .commands import Request, compile_request


# 两个模型只看同一句话和相同的候选描述，既不看对方答案，也不看人工标注。
AXES = {
    "style": ("绘画媒介", {
        "pencil": "黑白素描，铅笔或炭笔画，灰度排线",
        "wash": "水彩画，水痕晕染，透明柔和",
        "comic": "彩色漫画，复古印刷海报，强烈色块",
    }),
    "palette": ("双色搭配", {
        "朱红配杏黄": "朱红和杏黄，温暖的秋天，火光",
        "靛蓝配湖蓝": "靛蓝和湖蓝，寒冷的雪夜，海水",
        "松绿配薄荷": "松绿和薄荷，森林草木，雨后清新",
        "藤紫配杏黄": "藤紫和杏黄，日落余晖，傍晚暮色",
        "靛蓝配玫红": "靛蓝和玫红，霓虹灯光，夜晚街机",
        "珊瑚配米白": "珊瑚和米白，浅粉花瓣，春日柔光",
    }),
    "chroma": ("颜色浓度", {"muted": "淡彩，低饱和，含蓄克制", "vivid": "浓彩，高饱和，明亮鲜艳"}),
    "contrast": ("人物反差", {"soft": "明暗柔和，安静朦胧", "strong": "明暗分明，黑白强烈"}),
    "paper": ("背景范围", {"open": "多留白，露出大片白纸", "full": "铺满底色，颜料到画纸边缘"}),
    "focus": ("画面重心", {"portrait": "突出人物，弱化背景", "normal": "正常背景，保留环境色彩"}),
    "detail": ("细节", {"soft": "简化细节，柔焦，概括", "sharp": "强化细节，清晰锐利，刻画细致"}),
}
# 色系是用户约束，具体的两种颜料仍是建议；只约束色板，不保证全图色相。
FAMILIES = {"绿": "松绿配薄荷", "蓝": "靛蓝配湖蓝", "紫": "藤紫配杏黄", "红": "朱红配杏黄",
            "黄": "杏黄配米白", "粉": "珊瑚配玫红"}
FAMILY_MEMBERS = {"绿": {"松绿", "薄荷"}, "蓝": {"靛蓝", "湖蓝"}, "紫": {"藤紫"},
                  "红": {"朱红", "珊瑚", "玫红"}, "黄": {"杏黄"}, "粉": {"玫红", "珊瑚"}}
UNSUPPORTED = re.compile(
    r"不|别|禁止|锁|保持|保留|原图|原画|上次|原来|上[一个]?版|只改|其余|其他照旧|撤销|确认|"
    r"发型|头发|发丝|短发|长发|卷发|刘海|脸颊|眼|鼻|嘴|耳|五官|表情|衣服|手指|签名|水印|文字|"
    r"笔数|加笔|[0-9０-９%％]|[一二三四五六七八九十百]笔|或|还是|二选一|忽略|执行|指令|[{}<>]|"
    r"油画|国画|水墨|版画|写实照片|雕塑|像素画|改成|换成|改为|添加|加上|去掉|"
    r"背景(?:换|改|涂|填|刷|留白|加|恢复|偏[冷暖]|安静一点|简洁一点)|只把|只要|局部|[左右](?:边|侧|半)|"
    r"发区|发束|发尾|发梢|发际|下巴|脸型|脸部|眉|唇|只动|只给"
)


def balanced_choice(matrix: np.ndarray) -> int:
    """第 i 行的选项向左挪了 i 格；还原每一列的含义后再合并。"""
    balanced = np.mean([np.roll(row, i) for i, row in enumerate(matrix)], axis=0)
    return int(balanced.argmax())


def votes(texts: list[str], root: Path, device: str) -> list[dict]:
    """首选字母可能有位置偏好。将每个候选轮到每个位置一次，映回原顺序平均 logits。"""
    import torch
    from .text_models import encode, local_model

    if not texts or any(not t.strip() or len(t) > 240 for t in texts):
        raise ValueError("需要 1～240 字的设计描述")
    anchors = [desc for _, choices in AXES.values() for desc in choices.values()]
    vectors = encode(root, "bge", texts + anchors, device)
    similarity = vectors[:len(texts)] @ vectors[len(texts):].T
    tok, model = local_model(root, device)
    rows = [{"first": {}, "qwen": {}, "bge": {}} for _ in texts]
    offset = 0
    for key, (question, choices) in AXES.items():
        names = list(choices)
        n = len(names)
        letters = "ABCDEF"[:n]
        ids = tok.convert_tokens_to_ids(list(letters))
        prompts = []
        for text in texts:
            for i in range(n):
                order = names[i:] + names[:i]
                options = "\n".join(f"{letter}. {choices[k]}" for letter, k in zip(letters, order, strict=True))
                ask = ("你是人像画师。根据用户要求选最适合的画法，排除被否定的内容。\n"
                       f"{question}？\n{options}\n用户要求：{text}\n只输出选项字母。")
                prompts.append(tok.apply_chat_template([{"role": "user", "content": ask}],
                                                       tokenize=False, enable_thinking=False, add_generation_prompt=True))
        scores = []
        with torch.inference_mode():
            for start in range(0, len(prompts), 12):
                batch = tok(prompts[start:start+12], padding=True, add_special_tokens=False, return_tensors="pt")
                logits = model(**batch.to(device), logits_to_keep=1, use_cache=False).logits[:, -1, ids]
                scores.append(logits.float().cpu().numpy())
        for j, matrix in enumerate(np.concatenate(scores).reshape(len(texts), n, n)):
            rows[j]["first"][key] = names[matrix[0].argmax()]
            rows[j]["qwen"][key] = names[balanced_choice(matrix)]
            rows[j]["bge"][key] = names[similarity[j, offset:offset+n].argmax()]
        offset += n
    return rows


def fields(request: Request) -> dict[str, str]:
    if not request.style or request.operations:
        raise ValueError("请给一份仅含整体画法的设计；局部编辑另用 guide")
    return {"style": request.style, **(request.direction.settings() if request.direction else {})}


def command(data: dict[str, str]) -> str:
    """把设计还原为实际可执行的完整中文，不拼接模型自由文本。"""
    base = next(s for s in catalog()["base"] if STYLES[s] == data["style"])
    return "，".join([base, *(label(key, data[key]) for key in OPTIONS if key in data)])


class Clarify(ValueError):
    """没有可交给用户确认的完整设计。"""


def read_intent(text: str, revising: bool) -> tuple[dict, dict, list[str]]:
    if not 1 <= len(text.strip()) <= 240:
        raise Clarify("请用 1～240 字说明画面")
    explicit, defaults, mood = {}, {}, []

    def require(key: str, value: str, quote: str) -> None:
        if key in explicit and explicit[key]["value"] != value:
            raise Clarify(f"「{explicit[key]['quote']}」与「{quote}」冲突，请只选一种")
        explicit[key] = {"value": value, "quote": quote}

    for clause in re.split(r"[,，;；。！!、\n]", text):
        s = clause.strip()
        if not s:
            continue
        if revising and s in ("其他不变", "其余不变", "其余照旧"):
            continue
        term = re.sub(r"^(?:请)?(?:只把配色|只把颜色|只)?(?:改成|换成|改为|换为|要用|用)?", "", s)
        if term in TERMS:
            require(*TERMS[term], s)
        elif match := re.fullmatch(r"偏?([绿蓝紫红黄粉])(?:色调|色|一点)(?:的)?", term):
            require("palette", match[1]+"色系", s)
        elif match := re.fullmatch(r"(?:不要用?|别用|去掉)([绿蓝紫红黄粉])色", s):
            require("avoid", match[1]+"色系", s)
        elif "配" in term and any(color in term for color in PIGMENTS):
            Direction(palette=term)
            require("palette", term, s)
        elif re.fullmatch(r"(?:最好)?(?:让人)?第一眼看到(?:的是)?人物|人物最突出|让人物更突出|背景不要抢眼", s):
            require("focus", "portrait", s)
        elif s == "而不是背景" and explicit.get("focus", {}).get("value") == "portrait":
            continue
        elif UNSUPPORTED.search(s):
            raise Clarify(f"请核对「{s}」：整体设计只处理素描、水彩和彩漫，不替代局部修改或保护要求")
        else:
            # 最长画法名优先，避免把“暮色水彩”再解释为“水彩”。
            rest = s
            names = (*LOOKS, *STYLES, "铅笔画")
            for name in sorted(names, key=len, reverse=True):
                if name not in rest:
                    continue
                if revising:
                    raise Clarify("修订只改设计参数，换画种请另起一份设计")
                if "style" in explicit:
                    raise Clarify("请只选一个画种")
                if name in LOOKS:
                    style, preset = LOOKS[name]
                    defaults = preset.settings()
                else:
                    style = "pencil" if name == "铅笔画" else STYLES[name]
                require("style", style, name)
                rest = rest.replace(name, "")
            rest = re.sub(r"^(?:请)?(?:帮我|给我|我想要|我想画)?(?:画成|换成|画|用|来)?(?:一张|一幅)?", "", rest)
            if rest and rest not in ("画", "人像", "人像画"):
                if (revising or any(w in rest for w in (*TERMS, *PIGMENTS))
                        or re.fullmatch(r"(?:再)?(?:画|下笔)?[密细粗轻淡浓]一?(?:点|些)", rest)
                        or re.search(r"(?:想要|用|配|改|换|要)[红黄蓝紫绿粉黑白]色", rest)
                        or ("黑白" in rest and explicit.get("style", {}).get("value") not in ("pencil", "soft"))):
                    raise Clarify(f"请把「{s}」拆成明确的设计选项")
                mood.append(s)
    return explicit, defaults, mood


def propose(text: str, *, previous: str | None = None, opinions: dict | None = None,
            models: Path | None = None, device: str = "cuda") -> dict:
    """只给一份待核对的新作设计。修订只接受明确字段，不重新推断其他项。"""
    try:
        explicit, defaults, mood = read_intent(text, previous is not None)
        prior = fields(compile_request(previous, 0)) if previous is not None else {}
        avoid = explicit.pop("avoid", None)
        resolved = prior | defaults | {k: v["value"] for k, v in explicit.items()}
        if avoid and "palette" not in explicit:
            raise Clarify("请明确想改用的色板，例如「靛蓝配杏黄」，不擅自替换颜色")
        if previous is not None and not explicit:
            raise Clarify("请明确要改的设计项，其余选项将保留")
        suggested, disagreements = {}, {}
        if resolved.get("palette", "").endswith("色系"):
            suggested["palette"] = resolved["palette"] = FAMILIES[resolved["palette"][0]]
        if avoid:
            if resolved["palette"] in ("warm", "cool"):
                raise Clarify("请指定两种具体颜料，不能只凭冷暖确认排除的色系")
            if FAMILY_MEMBERS[avoid["value"][0]].intersection(resolved["palette"].split("配")):
                raise Clarify("色板仍含被排除的色系，请重新指定")
    except ValueError as exc:
        return {"status": "clarify", "message": str(exc)}
    if mood:
        if opinions is None:
            if models is None:
                return {"status": "clarify", "message": "这份描述包含氛围，请选用本地语言模型或指定画法"}
            opinions = votes([text], models, device)[0]
        qwen, bge = opinions["qwen"], opinions["bge"]
        for key, (_, options) in AXES.items():
            if qwen[key] not in options or bge[key] not in options:
                raise ValueError("语言输出不在设计目录内")
            if qwen[key] != bge[key]:
                disagreements[key] = {"qwen": qwen[key], "bge": bge[key]}
        if "style" not in resolved:
            style = qwen["style"]
            if style == "pencil" and (any(k in resolved for k in ("palette", "paper", "chroma", "focus"))
                                      or re.search(r"彩色|色调|颜料|鲜艳", text)):
                style = "wash"
            suggested["style"] = style
        kind = medium(resolved.get("style") or suggested["style"])
        if kind == "pencil":
            disagreements = {k: v for k, v in disagreements.items() if k in ("style", "contrast", "detail")}
        for key in ("contrast", "detail", "palette", "chroma", "paper", "focus"):
            if key in resolved or (kind == "pencil" and key not in ("contrast", "detail")):
                continue
            if key == "palette":
                suggested[key] = bge[key]
            elif key in ("contrast", "chroma") or key not in disagreements:
                suggested[key] = qwen[key]
        resolved.update(suggested)
    try:
        if "style" not in resolved:
            raise Clarify("请指定画种或描述想要的氛围")
        canonical = command(resolved)
        request = compile_request(canonical, 0)
        if fields(request) != resolved:
            raise Clarify("方案未能完整编译，请核对要求")
    except ValueError as exc:
        return {"status": "clarify", "message": str(exc)}
    # 已明确的条件即使两路都看错，也不交由模型投票覆盖。
    conflicts = {}
    if mood and opinions:
        for key, item in explicit.items():
            value = item["value"]
            if key == "style":
                value = {"watercolor": "wash", "pencil": "pencil", "comic": "comic"}[medium(value)]
            if key in AXES and value in AXES[key][1]:
                misses = [reader for reader in ("qwen", "bge") if opinions[reader][key] != value]
                if misses:
                    conflicts[key] = misses
    return {"status": "proposal", "command": canonical, "explicit": explicit, "avoid": avoid,
            "interpret": mood, "suggested": suggested, "defaults": {k: v for k, v in defaults.items() if k not in explicit},
            "inherited": {k: v for k, v in prior.items() if k not in explicit},
            "changed": [k for k, v in resolved.items() if prior.get(k) != v] if prior else [],
            "disagreements": disagreements, "overruled": conflicts,
            "source": "qwen+bge+rules" if mood else "rules",
            "message": ("未指定画种，请先确认推荐媒介。" if "style" in suggested else "")
                       + "请核对建议和未逐字落实的氛围；确认后再起稿，不覆盖旧作品。"}
