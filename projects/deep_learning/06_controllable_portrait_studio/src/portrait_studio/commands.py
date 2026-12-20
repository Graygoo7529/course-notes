"""离线受限中文：可选全局画种在前，局部增量在后；任一分句不明确就拒绝整句。"""

from dataclasses import dataclass
import re
import unicodedata

from .art import Direction, LOOKS, PIGMENTS, STYLES, TERMS
from .planning import Plan


# 仅在明确说“一点”时使用建议值。另有明确数字时不能回落到建议值。
PRESETS = {"密": ("add", 20), "细": ("width", 0.8), "粗": ("width", 1.2),
           "轻": ("pressure", 0.8), "淡": ("pressure", 0.8), "浓": ("pressure", 1.2)}
EYE_LOCKS = {"眼睛锁住", "锁住眼睛", "别动眼睛", "保护眉眼", "眼睛不变", "眼睛不要动", "别动眉眼"}
KEEP = {
    "位置不变": "path", "间距不变": "spacing", "位置和间距别变": "spacing",
    "位置和间距不变": "spacing", "别变粗": "no_thicker", "不要变粗": "no_thicker",
    "线宽不变": "width", "笔数不变": "count", "浓淡不变": "pressure", "别加粗": "no_thicker",
    "背景不变": "background", "只改头发": "background", "人物不动": "hair", "头发不动": "hair",
    "轮廓不变": "outline", "发型不变": "outline", "不要改发型": "outline",
}
BACKGROUNDS = {
    "留白": "white", "白色": "white", "浅蓝色": "blue", "薄荷绿": "mint", "轻染薄荷绿": "mint_wash",
    "偏暖一点": "warm", "偏冷一点": "cool", "加网点": "dots", "增加网点": "dots",
    "安静一点": "quiet", "简洁一点": "quiet",
}
HAIR_LOOKS = {
    "有层次": "depth", "有层次感": "depth", "有立体感": "depth",
    "浓密": "fullness", "密实": "fullness", "变密": "fullness", "密": "fullness",
    "有光泽": "shine", "有反光": "shine", "有高光": "shine",
    "光泽": "shine", "反光": "shine", "高光": "shine",
    "金色反光": "gold", "金色的反光": "gold", "金色高光": "gold",
    "铅笔排线": "graphite", "水彩罩染": "glaze", "漫画分色": "cel",
}


@dataclass(frozen=True)
class Request:
    style: str | None
    operations: tuple[Plan, ...]
    protect_eyes: bool
    direction: Direction | None = None

    def __post_init__(self) -> None:
        if self.direction:
            if not self.style:
                raise ConstraintError("整体设计需要先指定画种，不能直接套到旧作品")
            try:
                self.direction.validate(self.style)
            except ValueError as exc:
                raise ConstraintError(str(exc)) from exc
            if any(p.target == "background" for p in self.operations):
                raise ConstraintError("请先核对起稿设计，再单独修改背景")


class ConstraintError(ValueError):
    """已识别的硬约束失败，不能由语言改写绕过。"""


def _number(match: re.Match[str]) -> str:
    """只收规范且无歧义的一到九百九十九，拒绝“一百二”“三五”等省略写法。"""
    numeral = match[0]
    if numeral == "两":
        return "2"
    parts = re.fullmatch(r"(?:([一二两三四五六七八九])百)?(?:([一二三四五六七八九]?)十)?(零?)([一二三四五六七八九]?)", numeral)
    if not parts:
        raise ValueError("中文数字不明确，请用阿拉伯数字")
    hundred, ten, zero, unit = parts.groups()
    if (zero and not (hundred and ten is None and unit)
            or hundred and ((unit and ten is None and not zero) or ten == "")):
        raise ValueError("中文数字不明确，请用阿拉伯数字")
    digits = "零一二三四五六七八九"
    value = 100*(digits.index(hundred.replace("两", "二")) if hundred else 0)
    if ten is not None:
        value += 10*(digits.index(ten) if ten else 1)
    return str(value + (digits.index(unit) if unit else 0))


def normalize_numbers(text: str) -> str:
    sentence = unicodedata.normalize("NFKC", text).strip().rstrip("。!")
    if len(sentence) > 240 or re.search(r"[0-9零一二两三四五六七八九十百]\s+[0-9零一二两三四五六七八九十百]", sentence):
        raise ValueError("指令过长或笔数不明确")
    sentence = re.sub(r"\s+", "", sentence)
    sentence = re.sub(r"百分之([零一二三四五六七八九十]+|[0-9]+)", r"\1%", sentence)
    if re.search(r"\d[零一二两三四五六七八九十百]|[零一二两三四五六七八九十百]\d", sentence):
        raise ValueError("请勿混用中文与阿拉伯数字")
    return re.sub(r"[零一二两三四五六七八九十百]+(?=笔|根|条|%)", _number, sentence)


def _operation(clause: str) -> tuple[str, float]:
    body = re.sub(r"^(?:请)?(?:只)?(?:把|在)?(?:刚才的线|(?:这些|这层|新增的)?(?:头发|发丝|发区)(?:的)?(?:排线|线条)?)",
                  "", clause)
    if m := re.fullmatch(r"(?:新建|建立|铺|画)([1-9]\d{0,3})(?:笔|根|条)(?:发丝|排线)?", body):
        return "build", int(m[1])
    if m := re.fullmatch(r"(?:再)?(?:加|增加|多画)([1-9]\d{0,3})(?:笔|根|条)(?:发丝|排线)?", body):
        return "add", int(m[1])
    if m := re.fullmatch(r"(?:再)?(?:画|下笔)?([密细粗轻淡浓])一?(?:点|些)", body):
        return PRESETS[m[1]]
    if m := re.fullmatch(r"(?:再)?(?:画细|缩细|变细|加粗|画粗|减淡|画淡|画轻|加浓)([0-9]{1,3})%", body):
        fraction = int(m[1])/100
        if not 0 < fraction < 1:
            raise ConstraintError("请给出 1%～99% 的相对改变量")
        if "细" in body or "粗" in body:
            return "width", 1+fraction if "粗" in body else 1-fraction
        return "pressure", 1+fraction if "浓" in body else 1-fraction
    raise ValueError("未完整理解，请指定一项发丝修改，例如“头发再加20笔，别变粗”")


def _finish(clause: str, base: int) -> Plan | None:
    if clause == "去掉发束效果":
        return Plan(base, "clear", 0, "hair.finish")
    match = re.fullmatch(
        r"(?:请)?(?:只)?(?:让|把|给)?(?:头发|发束|发区)(?:顺着发束)?(?:看起来|画得|画成|画|用|增加|加)?"
        r"(稍微|轻微|明显|一点|一些|点)?(?:更加|更|再)?(.+?)(一点|一些)?", clause)
    if not match:
        return None
    degree, look, suffix = match.groups()
    action = HAIR_LOOKS.get(look)
    if not action:
        return None
    if suffix and degree == "明显":
        raise ConstraintError("请只选轻微或明显一档")
    light = (degree is not None and degree != "明显") or suffix is not None
    return Plan(base, action, 1 if light else 2, "hair.finish")


def compile_request(text: str, base: int) -> Request:
    sentence = normalize_numbers(text)
    clauses = re.split(r"[,;。、]", sentence)
    if any(s not in KEEP and re.search(r"卷发|发型|变卷|大卷|微卷|波浪|变长|留长|长发|短发|及肩|到下巴|到肩|蓬松", s)
           for s in clauses):
        raise ConstraintError("需要确认新轮廓、遮挡范围、局部重绘和重新建层，不能用发区材质替代")
    if any(word in sentence for word in ("发梢", "刘海", "左边", "右边", "脸颊", "眉毛")):
        raise ConstraintError("无法定位指定局部，请先点选或补画选区，不扩大到整片头发")
    if any(word in sentence for word in ("原图", "原有", "原来", "原画", "底稿", "旧线")):
        raise ConstraintError("原发丝仍是位图，不以新增笔层代替")
    first = re.sub(r"^(?:请)?(?:帮我|给我)?(?:画成|换成|改成|来|画)?(?:一张|一幅)?", "", clauses[0])
    style, defaults = LOOKS.get(first, (STYLES.get(first), None))
    if style:
        clauses.pop(0)
    operations: list[Plan] = []
    constraints: set[str] = set()
    eyes = False
    overrides = {}
    for clause in clauses:
        clause = clause.removeprefix("现在")
        if clause in TERMS or ("配" in clause and any(color in clause for color in PIGMENTS)):
            key, value = TERMS.get(clause, ("palette", clause))
            if key in overrides:
                raise ConstraintError("同一设计项只能明确指定一次，请核对配色、浓淡、明暗或纹理")
            overrides[key] = value
        elif clause in EYE_LOCKS:
            eyes = True
        elif clause in KEEP:
            constraints.add(KEEP[clause])
        elif clause == "恢复原背景":
            operations.append(Plan(base, "reset", 1, "background"))
        elif m := re.fullmatch(r"(只)?(?:把)?背景(?:换成|改成|用)?(.+)", clause):
            if m[1]:
                constraints.add("hair")
            if m[2] not in BACKGROUNDS:
                raise ValueError("未知背景要求，请选安静一点、留白、浅蓝、薄荷绿、轻染薄荷绿、冷暖或网点")
            operations.append(Plan(base, BACKGROUNDS[m[2]], 1, "background"))
        else:
            if clause.startswith(("只", "请只")):
                constraints.add("background")
            finish = _finish(clause, base)
            if finish is not None:
                operations.append(finish)
            else:
                try:
                    operations.append(Plan(base, *_operation(clause)))
                except ValueError:
                    if (any(look in clause for look in HAIR_LOOKS)
                            and re.search(r"头发|发区|发束|发丝", clause)):
                        raise ConstraintError("请明确发区层次、浓密或光泽，不能替换为加笔或改墨量") from None
                    raise
    if not operations and not style and not overrides:
        raise ValueError("缺少具体绘画操作")
    if "pressure" in constraints and any(p.target == "hair.finish" for p in operations):
        raise ConstraintError("材质会改变局部明暗；如果只想保持原笔层参数，请单独指定材质")
    if style and (constraints & {"hair", "background", "outline"} or eyes and not operations):
        raise ConstraintError("全图生成不能承诺保留旧画的像素，请分开描述")
    seen = set()
    for plan in operations:
        field = plan.target if plan.target != "hair.overlay" else plan.action
        if field in ("build", "add"):
            field = "count"
        if (field in seen or field in constraints
                or (field != "background" and "hair" in constraints)
                or (field == "width" and plan.value > 1 and "no_thicker" in constraints)
                or (field == "count" and "spacing" in constraints)
                or (plan.action == "build" and constraints & {"width", "pressure", "path", "no_thicker"})):
            raise ConstraintError("同一参数重复修改或与保持条件冲突，请澄清")
        seen.add(field)
    settings = (defaults.settings() if defaults else {}) | overrides
    try:
        direction = Direction(**settings) if settings else None
    except ValueError as exc:
        raise ConstraintError(str(exc)) from exc
    return Request(style, tuple(operations), eyes, direction)


def compile_edit(text: str, base: int, *, eyes_protected: bool) -> Plan:
    """兼容单操作调用者，不截断复合指令。"""
    request = compile_request(text, base)
    if request.style or len(request.operations) != 1:
        raise ValueError("此接口只接受一个局部修改")
    if request.protect_eyes and not eyes_protected:
        raise ValueError("没有可核对的眉眼保护区，请先确认选区")
    return request.operations[0]
