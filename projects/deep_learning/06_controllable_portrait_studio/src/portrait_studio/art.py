"""画法是可展开的起稿参数，不是新模型。编译、菜单与设计说明共用这份目录。"""

from dataclasses import asdict, dataclass


STYLES = {
    "铅笔素描": "pencil", "素描": "pencil", "柔和素描": "soft",
    "透明水彩": "watercolor", "水彩": "watercolor", "层次水彩": "wash",
    "彩色漫画": "comic", "漫画": "comic", "彩漫": "comic", "高对比漫画": "bold",
}
PIGMENTS = {
    "靛蓝": (36, 45, 129), "湖蓝": (33, 159, 215), "松绿": (12, 108, 91),
    "薄荷": (133, 221, 188), "藤紫": (121, 73, 181), "玫红": (235, 41, 125),
    "珊瑚": (244, 94, 74), "朱红": (204, 49, 28), "杏黄": (255, 181, 52),
    "米白": (255, 239, 203),
}
# 每个选项的第一种说法也是界面显示名。
OPTIONS = {
    "palette": {"暖色调": "warm", "秋日暖调": "warm", "冷色调": "cool", "青蓝冷调": "cool"},
    "paper": {"多留白": "open", "留白多一些": "open", "铺满底色": "full", "色块铺满": "full"},
    "chroma": {"淡彩": "muted", "颜色淡一点": "muted", "不要太鲜艳": "muted",
               "浓彩": "vivid", "颜色浓一点": "vivid"},
    "contrast": {"明暗柔和": "soft", "降低反差": "soft", "明暗分明": "strong", "加强反差": "strong"},
    "detail": {"简化细节": "soft", "强化细节": "sharp"},
    "focus": {"突出人物": "portrait", "弱化背景": "portrait", "正常背景": "normal"},
    "texture": {"交叉排线": "hatch", "炭粉颗粒": "grain", "湿画晕染": "wet", "水彩飞白": "dry",
                "斜纹底": "stripes", "网点底": "dots", "放射底": "rays"},
}
TEXTURES = {"pencil": ("hatch", "grain"), "watercolor": ("wet", "dry"), "comic": ("stripes", "dots", "rays")}
TERMS = {word: (key, value) for key, options in OPTIONS.items() for word, value in options.items()}


def medium(style: str) -> str:
    return {"pencil": "pencil", "soft": "pencil", "watercolor": "watercolor",
            "wash": "watercolor", "comic": "comic", "bold": "comic"}[style]


def color_pair(name: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    parts = name.split("配")
    if len(parts) != 2 or parts[0] == parts[1] or not all(p in PIGMENTS for p in parts):
        raise ValueError("请指定两种不同的登记颜色，例如「靛蓝配杏黄」")
    return PIGMENTS[parts[0]], PIGMENTS[parts[1]]


def label(key: str, value: str) -> str:
    return next((word for word, option in OPTIONS[key].items() if option == value), value)


@dataclass(frozen=True)
class Direction:
    """只在整体起稿时生效，不是对已有背景的写权限。"""
    palette: str | None = None
    paper: str | None = None
    chroma: str | None = None
    contrast: str | None = None
    detail: str | None = None
    focus: str | None = None
    texture: str | None = None

    def __post_init__(self) -> None:
        settings = self.settings()
        if not settings:
            raise ValueError("缺少起稿设计")
        for key, value in settings.items():
            if not isinstance(value, str):
                raise ValueError("需要已登记的设计选项")
            if key == "palette" and value not in OPTIONS[key].values():
                color_pair(value)
            elif value not in OPTIONS[key].values():
                raise ValueError("未知起稿设计")

    def settings(self) -> dict[str, str]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    def validate(self, style: str) -> None:
        if style not in STYLES.values():
            raise ValueError("未知画种")
        kind = medium(style)
        if kind == "pencil" and (self.palette or self.paper or self.chroma or self.focus):
            raise ValueError("素描仅支持明暗、细节和素描纹理；配色与留白请选水彩或漫画")
        if self.texture and self.texture not in TEXTURES[kind]:
            raise ValueError("该纹理不适用于当前媒介，请核对画种")

    def words(self) -> list[str]:
        return [label(k, v) for k, v in self.settings().items()]

    def record(self) -> tuple[int, dict]:
        settings = self.settings()
        if settings.keys() <= {"palette", "paper"} and self.palette in (None, "warm", "cool"):
            # 第 22 章的双字段存档（含未指定的空值）。
            return 2, {"palette": self.palette, "paper": self.paper}
        return 3, settings


# 显式指定的选项覆盖配方默认值；同一条指令内重复指定则追问。
LOOKS = {
    "晨雾素描": ("soft", Direction(contrast="soft", detail="soft", texture="hatch")),
    "炭笔素描": ("pencil", Direction(contrast="strong", detail="sharp", texture="grain")),
    "花信水彩": ("wash", Direction("珊瑚配玫红", "open", chroma="muted", contrast="soft", texture="wet")),
    "雨林水彩": ("watercolor", Direction("松绿配薄荷", "full", chroma="vivid", detail="sharp", texture="dry")),
    "暮色水彩": ("wash", Direction("藤紫配杏黄", "full", chroma="vivid", contrast="strong", texture="wet")),
    "复古彩漫": ("comic", Direction("松绿配朱红", "full", chroma="muted", texture="dots")),
    "霓虹漫画": ("bold", Direction("靛蓝配玫红", "full", chroma="vivid", detail="sharp", texture="rays")),
    "晴空漫画": ("comic", Direction("湖蓝配米白", "open", contrast="soft", texture="stripes")),
}


def catalog() -> dict:
    """只读，无需载入图像、Torch 或语言服务。"""
    bases = {}
    for name, value in STYLES.items():
        bases.setdefault(value, name)
    return {
        "base": list(bases.values()),
        "looks": {name: "，".join([bases[style], *d.words()]) for name, (style, d) in LOOKS.items()},
        "options": {key: list(values) for key, values in OPTIONS.items() if key != "texture"},
        "textures": {kind: [w for w, v in OPTIONS["texture"].items() if v in values]
                     for kind, values in TEXTURES.items()},
        "pigments": dict(PIGMENTS), "example": "暮色水彩，靛蓝配杏黄，颜色淡一点，突出人物",
    }
