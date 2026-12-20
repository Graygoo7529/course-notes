"""中文与手写入口共用的增量计划、图层参数和能力检查。"""

from dataclasses import dataclass, replace
import math

from .drawing import Stroke, scale_width


class Refusal(ValueError):
    """可解释的操作拒绝。资产损坏、模型错误等仍由调用方处理。"""

    def __init__(self, reason: str, message: str):
        self.reason = reason
        super().__init__(message)


BACKGROUND_EFFECTS = ("white", "blue", "mint", "mint_wash", "warm", "cool", "dots", "quiet", "reset")
# 视觉目标 → (局部媒介覆盖；None 表示跟随原稿, 明暗策略)
FINISHES = {
    "depth": (None, "depth"), "fullness": (None, "fullness"), "shine": (None, "shine"),
    "graphite": ("pencil", "depth"), "glaze": ("watercolor", "depth"),
    "cel": ("comic", "depth"), "gold": ("comic", "shine"),
}


@dataclass(frozen=True)
class Layer:
    # 候选是不可变有序表；count 表示激活其前缀。未来局部逐笔编辑才需单独的 ID 集合。
    count: int = 0
    width_scale: float = 1.0
    pressure_scale: float = 1.0
    background: str = "reset"
    finish: str = "none"
    strength: int = 0

    def active(self, bank: tuple[Stroke, ...]) -> tuple[Stroke, ...]:
        strokes = scale_width(bank[:self.count], self.width_scale)
        return tuple(replace(s, opacity=s.opacity*self.pressure_scale) for s in strokes)


@dataclass(frozen=True)
class Plan:
    base_revision: int
    action: str
    value: float
    target: str = "hair.overlay"


def apply(plan: Plan, layer: Layer, capacity: int) -> Layer:
    """先检查目标和允许的改动，再选择能满足全部要求的最浅操作。"""
    if plan.target == "hair.finish":
        if type(plan.value) is not int:
            raise ValueError("发束效果需要整数档位")
        if plan.action == "clear" and plan.value == 0:
            if layer.finish == "none":
                raise Refusal("missing_layer", "当前没有发束效果可移除")
            return replace(layer, finish="none", strength=0)
        if plan.action not in FINISHES or plan.value not in (1, 2):
            raise ValueError("未知发束效果或强度")
        return replace(layer, finish=plan.action, strength=int(plan.value))
    if plan.target == "background":
        if plan.action not in BACKGROUND_EFFECTS or type(plan.value) is not int or plan.value != 1:
            raise ValueError("不支持的背景画法")
        if layer.background == "quiet_reviewed" and plan.action != "reset":
            raise Refusal("existing_background", "请先恢复原背景，补充选区不能沿用到其他操作")
        if plan.action == "quiet" and layer.background != "reset":
            raise Refusal("existing_background", "请先恢复底稿背景，再柔化纹理；不会擅自替换已确认的背景效果")
        return replace(layer, background=plan.action)
    if plan.target not in ("hair", "hair.overlay"):
        raise ValueError("目标无法定位，请先点选或补画选区")
    if plan.action == "reshape":
        raise ValueError("改变发型需局部重绘并重新建层；本阶段不执行扩散")
    if plan.target == "hair":
        raise ValueError("原发丝仍是位图，需要先分解或重新建层；不能用新增笔层代替")
    if plan.action not in ("build", "add", "width", "pressure"):
        raise ValueError("不支持该绘画操作")
    if type(plan.value) not in (float, int) or not math.isfinite(plan.value) or plan.value <= 0:
        raise ValueError("数值必须为正且有限")
    if plan.action == "build" and layer.count:
        raise Refusal("existing_layer", "笔层已存在，不能重建覆盖；请改用 add")
    if plan.action != "build" and not layer.count:
        raise Refusal("missing_layer", "没有可编辑的发丝层，请先确认 build 新增笔层")
    if plan.action in ("build", "add"):
        if not float(plan.value).is_integer():
            raise ValueError("笔画数量必须为整数")
        if plan.value > capacity - layer.count:
            raise Refusal("capacity", f"候选不足，还可增加 {capacity - layer.count} 笔；未执行部分修改")
        return replace(layer, count=layer.count + int(plan.value))
    if plan.action == "width":
        width = layer.width_scale * plan.value
        if not 0.1 <= width <= 3:
            raise Refusal("range", "累计线宽倍率须在 [0.1, 3] 内")
        return replace(layer, width_scale=width)
    pressure = layer.pressure_scale * plan.value
    if not 0.1 <= pressure <= 1.5:
        raise Refusal("range", "累计浓淡倍率须在 [0.1, 1.5] 内")
    return replace(layer, pressure_scale=pressure)
