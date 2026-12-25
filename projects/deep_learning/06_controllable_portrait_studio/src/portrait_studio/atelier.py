"""纸上画室交互编排层：融合多元自然素描与设色风格、LLM 自主配方设计及全层次可逆创作。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from io import BytesIO
import json
import logging
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import time
from typing import TYPE_CHECKING
from uuid import uuid4
import warnings

import numpy as np
from PIL import Image, ImageFilter

from .art import LOOKS, OPTIONS, PIGMENTS, STYLES, color_pair, label, medium as art_medium
from .assets import Canvas
from .commands import EYE_LOCKS, HAIR_LOOKS, Request, compile_request, normalize_numbers
from .decisions import MODELS as DECISION_MODELS, audit as run_decision_audit
from .drawing import Stroke, hair_candidates, render, write_region
from .hairstyle import HairIntent, draw_guide, locate as locate_head, parse_hair, propose as propose_hair, resolve_hair
from .language import configured, post_text, _post
from .planning import FINISHES, Layer, Plan, Refusal
from .studio import Studio
from .validation import SIZE, WEIGHTS, checked

if TYPE_CHECKING:
    from .application import Workshop


CUHK_LORA_SHA = "08641d1e15b99e40cd61a8096e8c5ee8fa64652694159c5c38df3bfe9b14d04b"
APDRAWING_LORA_SHA = "2a2cb0d9b286a59944a8c14b769cab45171af610304277b101356a9bf7318035"
FACTOR_STRUCTURE_SHA = "8a35a50b1b1e164c3c9918b4969ead7e5ca305524dbd6ba53df90c79e48f660f"
SUPERVISED_BRUSH_SHA = "51a91d05dfe6e283d0771871fe824ce062b7c51851628e52ce2ff8e586266274"

PAPER_TINTS: dict[str, tuple[str, tuple[int, int, int]]] = {
    "pure": ("纯粹白纸", (255, 255, 255)),
    "warm": ("古典暖米纸", (250, 243, 230)),
    "cool": ("静谧冷灰纸", (241, 245, 249)),
    "vintage": ("怀旧旧书页", (243, 232, 211)),
}

PUBLIC_SAMPLES: tuple[tuple[str, str, str, str], ...] = (
    (
        "eileen_collins",
        "NASA 航天员肖像（公有领域）",
        "04_unet_face_cartoon/data/public/eileen_collins.jpg",
        "8365fc4c001f7dab9398664cd37e45cdbdc744cd31de9cb1c3eced41b4432fc9",
    ),
    (
        "barack_obama",
        "官方公开肖像（CC BY 3.0）",
        "04_unet_face_cartoon/data/public/barack_obama.jpg",
        "1ff5f7ed65cab8d1234053e260cce902b47be7dc2e946063e1d3f59537ba3bfb",
    ),
)

STYLE_BASES: dict[str, dict] = {
    "sketch_artist": {
        "title": "清雅画师素描",
        "medium": "pencil",
        "legacy_style": "pencil",
        "adapter": "cuhk",
        "fallback_adapter": "fs2k-1",
        "strength": 0.28,
        "steps": 28,
        "summary": "纸面通透留白，铅笔排线克制细腻，忠实保留人物神态",
        "default_tint": "pure",
        "default_texture": "hatch",
    },
    "sketch_line": {
        "title": "清朗速写线描",
        "medium": "pencil",
        "legacy_style": "pencil",
        "adapter": "fs2k-0",
        "fallback_adapter": "fs2k-1",
        "strength": 0.25,
        "steps": 28,
        "summary": "线条清朗利落，轮廓干净灵动，如写生速写手稿",
        "default_tint": "pure",
        "default_texture": "hatch",
    },
    "pencil": {
        "title": "浓重炭笔素描",
        "medium": "pencil",
        "legacy_style": "pencil",
        "adapter": "fs2k-1",
        "fallback_adapter": "fs2k-1",
        "strength": 0.31,
        "steps": 30,
        "summary": "明暗反差深邃饱满，富有炭粉颗粒与立体体积感",
        "default_tint": "pure",
        "default_texture": "grain",
    },
    "soft": {
        "title": "温润擦笔素描",
        "medium": "pencil",
        "legacy_style": "soft",
        "adapter": "fs2k-2",
        "fallback_adapter": "fs2k-2",
        "strength": 0.27,
        "steps": 28,
        "summary": "影调柔和朦胧，过渡轻柔安静，如旧书插画",
        "default_tint": "warm",
        "default_texture": "hatch",
    },
    "watercolor": {
        "title": "透明水彩",
        "medium": "watercolor",
        "legacy_style": "watercolor",
        "adapter": "watercolor",
        "fallback_adapter": "watercolor",
        "strength": 0.30,
        "steps": 30,
        "summary": "清透水痕与纸面留白交融，笔触松弛自然",
        "default_palette": ("湖蓝配珊瑚", (33, 159, 215), (244, 94, 74)),
        "default_texture": "wet",
    },
    "wash": {
        "title": "层次水彩",
        "medium": "watercolor",
        "legacy_style": "wash",
        "adapter": "watercolor",
        "fallback_adapter": "watercolor",
        "strength": 0.31,
        "steps": 30,
        "summary": "层叠水色晕染，人物明暗与氛围层次温润醇厚",
        "default_palette": ("藤紫配杏黄", (121, 73, 181), (255, 181, 52)),
        "default_texture": "wet",
    },
    "comic": {
        "title": "复古彩漫",
        "medium": "comic",
        "legacy_style": "comic",
        "adapter": "comic",
        "fallback_adapter": "comic",
        "strength": 0.28,
        "steps": 28,
        "summary": "鲜明墨线勾勒与复古印刷色块网点",
        "default_palette": ("松绿配朱红", (12, 108, 91), (204, 49, 28)),
        "default_texture": "dots",
    },
    "bold": {
        "title": "撞色漫画",
        "medium": "comic",
        "legacy_style": "bold",
        "adapter": "comic",
        "fallback_adapter": "comic",
        "strength": 0.32,
        "steps": 30,
        "summary": "高对比赛璐珞光影与戏剧感波普撞色",
        "default_palette": ("靛蓝配玫红", (36, 45, 129), (235, 41, 125)),
        "default_texture": "rays",
    },
}

QUICK_PRESETS: list[dict] = [
    {"id": "sketch_artist", "label": "清雅素描", "medium": "pencil", "dots": ["#2c2b29", "#f4f1ea"]},
    {"id": "soft", "label": "旧书擦笔", "medium": "pencil", "dots": ["#5c554c", "#faf3e6"]},
    {"id": "pencil", "label": "深邃炭笔", "medium": "pencil", "dots": ["#161616", "#e6e4de"]},
    {"id": "sketch_line", "label": "清朗速写", "medium": "pencil", "dots": ["#33383b", "#ffffff"]},
    {"id": "watercolor", "label": "清透水彩", "medium": "watercolor", "dots": ["#219fd7", "#f45e4a"]},
    {"id": "wash", "label": "暮色水彩", "medium": "watercolor", "dots": ["#7949b5", "#ffb534"]},
    {"id": "comic", "label": "复古彩漫", "medium": "comic", "dots": ["#0c6c5b", "#cc311c"]},
    {"id": "bold", "label": "霓虹彩漫", "medium": "comic", "dots": ["#242d81", "#eb297d"]},
]


def _clamp_rgb(rgb: list[int] | tuple[int, int, int]) -> tuple[int, int, int]:
    if len(rgb) != 3:
        raise ValueError("RGB 颜色需要三个通道")
    r, g, b = (max(0, min(255, int(v))) for v in rgb)
    return (r, g, b)


@dataclass(frozen=True)
class AtelierDesign:
    base_style: str
    title: str
    summary: str
    medium: str
    palette_name: str | None = None
    primary_rgb: tuple[int, int, int] | None = None
    accent_rgb: tuple[int, int, int] | None = None
    paper_tint: str = "pure"
    paper: str | None = None
    chroma: str | None = None
    contrast: str | None = None
    detail: str | None = None
    focus: str | None = None
    texture: str | None = None

    def __post_init__(self) -> None:
        if self.base_style not in STYLE_BASES:
            raise ValueError(f"未知画风基底：{self.base_style}")
        expected_medium = STYLE_BASES[self.base_style]["medium"]
        if self.medium != expected_medium:
            object.__setattr__(self, "medium", expected_medium)
        if self.paper_tint not in PAPER_TINTS:
            object.__setattr__(self, "paper_tint", "pure")
        if self.paper not in (None, "open", "full"):
            object.__setattr__(self, "paper", None)
        if self.chroma not in (None, "muted", "vivid"):
            object.__setattr__(self, "chroma", None)
        if self.contrast not in (None, "soft", "strong"):
            object.__setattr__(self, "contrast", None)
        if self.detail not in (None, "soft", "sharp"):
            object.__setattr__(self, "detail", None)
        if self.focus not in (None, "portrait", "normal"):
            object.__setattr__(self, "focus", None)
        valid_textures = {
            "pencil": ("hatch", "grain"),
            "watercolor": ("wet", "dry"),
            "comic": ("dots", "stripes", "rays"),
        }[self.medium]
        if self.texture not in (None, *valid_textures):
            object.__setattr__(self, "texture", STYLE_BASES[self.base_style]["default_texture"])
        if self.medium == "pencil":
            object.__setattr__(self, "palette_name", None)
            object.__setattr__(self, "primary_rgb", None)
            object.__setattr__(self, "accent_rgb", None)
            object.__setattr__(self, "chroma", None)
        else:
            p_rgb = _clamp_rgb(self.primary_rgb) if self.primary_rgb else None
            a_rgb = _clamp_rgb(self.accent_rgb) if self.accent_rgb else None
            if p_rgb and a_rgb:
                dist = sum((a - b) ** 2 for a, b in zip(p_rgb, a_rgb)) ** 0.5
                if dist < 24:
                    a_rgb = (max(0, 255 - p_rgb[0]), min(255, p_rgb[1] + 40), max(0, 255 - p_rgb[2]))
                object.__setattr__(self, "primary_rgb", p_rgb)
                object.__setattr__(self, "accent_rgb", a_rgb)
            else:
                name, left, right = STYLE_BASES[self.base_style]["default_palette"]
                object.__setattr__(self, "palette_name", self.palette_name or name)
                object.__setattr__(self, "primary_rgb", left)
                object.__setattr__(self, "accent_rgb", right)

    def badges(self) -> list[str]:
        items = [STYLE_BASES[self.base_style]["title"]]
        if self.medium == "pencil":
            if self.paper_tint != "pure":
                items.append(PAPER_TINTS[self.paper_tint][0])
            if self.contrast:
                items.append("明暗柔和" if self.contrast == "soft" else "明暗深邃")
            if self.texture:
                items.append("细腻排线" if self.texture == "hatch" else "炭粉颗粒")
        else:
            if self.palette_name:
                items.append(self.palette_name)
            if self.chroma:
                items.append("淡彩克制" if self.chroma == "muted" else "色彩饱满")
            if self.paper:
                items.append("通透留白" if self.paper == "open" else "满铺设色")
            if self.texture:
                items.append(label("texture", self.texture))
        return items

    def dots(self) -> list[str]:
        if self.medium == "pencil":
            ink = "#4a453e" if self.contrast == "soft" else "#1b1a18"
            pr, pg, pb = PAPER_TINTS[self.paper_tint][1]
            return [ink, f"#{pr:02x}{pg:02x}{pb:02x}"]
        p = self.primary_rgb or (33, 159, 215)
        a = self.accent_rgb or (244, 94, 74)
        return [f"#{p[0]:02x}{p[1]:02x}{p[2]:02x}", f"#{a[0]:02x}{a[1]:02x}{a[2]:02x}"]

    def preview_params(self) -> dict:
        paper_rgb = PAPER_TINTS[self.paper_tint][1]
        return {
            "medium": self.medium,
            "base_style": self.base_style,
            "title": self.title,
            "primary_rgb": list(self.primary_rgb) if self.primary_rgb else [42, 40, 38],
            "accent_rgb": list(self.accent_rgb) if self.accent_rgb else list(paper_rgb),
            "paper_rgb": list(paper_rgb),
            "chroma": self.chroma or "normal",
            "contrast": self.contrast or ("soft" if self.base_style == "soft" else "normal"),
            "detail": self.detail or "normal",
            "paper": self.paper or "normal",
            "texture": self.texture or STYLE_BASES[self.base_style]["default_texture"],
        }


def preset_design(preset_id: str) -> AtelierDesign:
    key = preset_id if preset_id in STYLE_BASES else "sketch_artist"
    info = STYLE_BASES[key]
    if info["medium"] == "pencil":
        return AtelierDesign(
            base_style=key,
            title=info["title"],
            summary=info["summary"],
            medium="pencil",
            paper_tint=info["default_tint"],
            contrast="soft" if key == "soft" else ("strong" if key == "pencil" else None),
            detail="soft" if key == "soft" else ("sharp" if key in ("pencil", "sketch_line") else None),
            texture=info["default_texture"],
        )
    p_name, left, right = info["default_palette"]
    return AtelierDesign(
        base_style=key,
        title=info["title"],
        summary=info["summary"],
        medium=info["medium"],
        palette_name=p_name,
        primary_rgb=left,
        accent_rgb=right,
        chroma="muted" if key == "watercolor" else "vivid",
        paper="open" if key == "watercolor" else "full",
        texture=info["default_texture"],
    )


MOOD_GALLERY: list[tuple[tuple[str, ...], AtelierDesign]] = [
    (("旧书", "插画", "羊皮纸", "复古素描", "古典素描", "暖米", "暖纸"), AtelierDesign(
        base_style="soft", title="旧书暖纸 · 素描",
        summary="柔和克制的铅笔排线落在微暖书页纸上，安静而有年代余温",
        medium="pencil", paper_tint="warm", contrast="soft", detail="soft", texture="hatch",
    )),
    (("炭笔", "深邃", "雕塑", "黑白反差", "暗调素描", "戏剧"), AtelierDesign(
        base_style="pencil", title="深邃炭笔 · 肖像",
        summary="拉开人物光影层次，以饱满炭粉颗粒塑造深邃眉眼",
        medium="pencil", paper_tint="pure", contrast="strong", detail="sharp", texture="grain",
    )),
    (("速写", "清朗", "钢笔", "线描", "博物", "干净线条", "白描"), AtelierDesign(
        base_style="sketch_line", title="清朗速写 · 线稿",
        summary="利落干净的写生线条，保留充裕通透的白纸呼吸感",
        medium="pencil", paper_tint="pure", contrast="strong", detail="sharp", texture="hatch",
    )),
    (("冬日", "清冽", "冷灰", "雪晨", "安静素描", "清雅素描", "铅笔"), AtelierDesign(
        base_style="sketch_artist", title="清雅冷灰 · 铅笔",
        summary="微冷素描纸底衬托细腻克制的手绘铅笔神态",
        medium="pencil", paper_tint="cool", contrast="soft", detail="sharp", texture="hatch",
    )),
    (("秋天", "傍晚", "怀旧", "余晖", "暮色", "温柔", "安静"), AtelierDesign(
        base_style="wash", title="秋暮余温 · 水彩",
        summary="低饱和赭石暖琥珀与静谧灰紫水痕交织，温润克制而不刺眼",
        medium="watercolor", palette_name="暮紫配秋琥珀",
        primary_rgb=(104, 82, 128), accent_rgb=(219, 158, 92),
        chroma="muted", contrast="soft", paper="open", focus="portrait", texture="wet",
    )),
    (("雨后", "森林", "清晨", "草木", "松绿", "海风", "清透"), AtelierDesign(
        base_style="watercolor", title="雨林新晴 · 水彩",
        summary="清透松石绿与薄荷水色自然渗开，留出舒展白纸",
        medium="watercolor", palette_name="松绿配薄荷",
        primary_rgb=(18, 114, 96), accent_rgb=(142, 222, 192),
        chroma="muted", contrast="soft", paper="open", focus="portrait", texture="wet",
    )),
    (("电影", "夜雨", "潮湿", "旧金", "暗绿", "王家卫", "复古夜"), AtelierDesign(
        base_style="wash", title="旧金夜雨 · 水彩",
        summary="潮湿深苔绿与暖调旧金光影晕染，浓郁电影叙事氛围",
        medium="watercolor", palette_name="苔绿配旧金",
        primary_rgb=(36, 78, 66), accent_rgb=(216, 166, 84),
        chroma="muted", contrast="strong", paper="full", focus="normal", texture="wet",
    )),
    (("春日", "花瓣", "温柔水彩", "浅粉", "珊瑚", "明朗"), AtelierDesign(
        base_style="watercolor", title="春信微风 · 水彩",
        summary="轻柔珊瑚粉与暖米白纸相映，明快轻盈",
        medium="watercolor", palette_name="珊瑚配米白",
        primary_rgb=(238, 108, 92), accent_rgb=(252, 236, 204),
        chroma="muted", contrast="soft", paper="open", focus="portrait", texture="dry",
    )),
    (("霓虹", "街机", "赛博", "夜晚漫画", "波普", "强烈漫画"), AtelierDesign(
        base_style="bold", title="夜幕霓虹 · 彩漫",
        summary="高对比深靛蓝墨影碰撞霓虹玫红，张力鲜明",
        medium="comic", palette_name="靛蓝配玫红",
        primary_rgb=(36, 45, 129), accent_rgb=(235, 41, 125),
        chroma="vivid", contrast="strong", paper="full", detail="sharp", texture="rays",
    )),
    (("海报", "复古漫", "印刷", "撞色", "网点"), AtelierDesign(
        base_style="comic", title="复古画报 · 彩漫",
        summary="松绿与朱红复古印刷网点衬底，墨线干净利落",
        medium="comic", palette_name="松绿配朱红",
        primary_rgb=(12, 108, 91), accent_rgb=(204, 49, 28),
        chroma="muted", contrast="strong", paper="full", texture="dots",
    )),
]

COLOR_FAMILIES: dict[str, tuple[str, tuple[int, int, int], tuple[int, int, int]]] = {
    "绿": ("松绿配薄荷", (12, 108, 91), (133, 221, 188)),
    "蓝": ("靛蓝配湖蓝", (36, 45, 129), (33, 159, 215)),
    "紫": ("藤紫配杏黄", (121, 73, 181), (255, 181, 52)),
    "红": ("朱红配杏黄", (204, 49, 28), (255, 181, 52)),
    "黄": ("杏黄配米白", (255, 181, 52), (255, 239, 203)),
    "粉": ("珊瑚配米白", (244, 94, 74), (255, 239, 203)),
    "金": ("苔绿配旧金", (38, 76, 65), (218, 170, 88)),
    "灰": ("雾蓝配冷灰", (74, 98, 122), (218, 225, 232)),
}


def _explicit_medium(text: str) -> str | None:
    if re.search(r"素描|铅笔|炭笔|速写|线描|黑白手稿|白描|擦笔", text):
        return "pencil"
    if re.search(r"水彩|水痕|淡彩水色|晕染", text):
        return "watercolor"
    if re.search(r"漫画|彩漫|波普|赛璐珞|网点海报", text):
        return "comic"
    return None


def _apply_text_tweaks(design: AtelierDesign, text: str) -> AtelierDesign:
    updates: dict = {}
    forced_medium = _explicit_medium(text)
    if forced_medium and forced_medium != design.medium:
        base_map = {"pencil": "sketch_artist", "watercolor": "watercolor", "comic": "comic"}
        design = preset_design(base_map[forced_medium])

    if design.medium == "pencil":
        if re.search(r"炭笔|浓重|深邃|重一点|颗粒", text):
            updates.update(base_style="pencil", contrast="strong", texture="grain")
        elif re.search(r"柔和|擦笔|朦胧|轻柔|温柔|安静", text):
            updates.update(base_style="soft", contrast="soft", detail="soft")
        elif re.search(r"速写|清朗|利落|干净线条|线描", text):
            updates.update(base_style="sketch_line", detail="sharp", texture="hatch")
        elif re.search(r"画师|清雅|自然素描", text):
            updates.update(base_style="sketch_artist")

        if re.search(r"暖米|古典纸|微暖", text):
            updates["paper_tint"] = "warm"
        elif re.search(r"旧书|羊皮纸|怀旧|泛黄", text):
            updates["paper_tint"] = "vintage"
        elif re.search(r"冷灰|清冷|冷调纸", text):
            updates["paper_tint"] = "cool"
        elif re.search(r"纯白|白纸|干净白底", text):
            updates["paper_tint"] = "pure"
    else:
        for p1 in PIGMENTS:
            for p2 in PIGMENTS:
                if p1 != p2 and f"{p1}配{p2}" in text:
                    updates.update(palette_name=f"{p1}配{p2}", primary_rgb=PIGMENTS[p1], accent_rgb=PIGMENTS[p2])
        if "palette_name" not in updates:
            single_pigment_map = {
                "松绿": "绿", "薄荷": "绿", "靛蓝": "蓝", "湖蓝": "蓝",
                "藤紫": "紫", "朱红": "红", "珊瑚": "粉", "玫红": "粉", "杏黄": "黄",
            }
            avoid = set(re.findall(r"(?:不要|别用|去掉)([绿蓝紫红黄粉])", text))
            picked = next((single_pigment_map[p] for p in single_pigment_map if p in text and single_pigment_map[p] not in avoid), None)
            if picked is None:
                picked = next((c for c in COLOR_FAMILIES if (f"偏{c}" in text or f"{c}色" in text) and c not in avoid), None)
            if picked:
                p_name, left, right = COLOR_FAMILIES[picked]
                updates.update(palette_name=p_name, primary_rgb=left, accent_rgb=right)
            elif avoid:
                fallback = "绿" if "绿" not in avoid else "蓝"
                p_name, left, right = COLOR_FAMILIES[fallback]
                updates.update(palette_name=p_name, primary_rgb=left, accent_rgb=right)
        if re.search(r"不要太鲜艳|淡一点|淡彩|克制|素雅|清淡|柔和一点", text):
            updates["chroma"] = "muted"
        elif re.search(r"鲜艳|浓彩|浓郁|饱满|强烈色彩", text):
            updates["chroma"] = "vivid"
        if re.search(r"多留白|留白|通透|呼吸感", text):
            updates["paper"] = "open"
        elif re.search(r"铺满|满底|满铺", text):
            updates["paper"] = "full"
        if design.medium == "watercolor":
            if re.search(r"飞白|干笔|纸纹", text):
                updates["texture"] = "dry"
            elif re.search(r"湿染|晕染|水痕", text):
                updates["texture"] = "wet"
        elif design.medium == "comic":
            if re.search(r"放射", text):
                updates["texture"] = "rays"
            elif re.search(r"斜纹", text):
                updates["texture"] = "stripes"
            elif re.search(r"网点", text):
                updates["texture"] = "dots"

    if re.search(r"突出人物|弱化背景|第一眼看到人物", text):
        updates["focus"] = "portrait"
    if re.search(r"反差柔和|明暗柔和|不要太黑", text):
        updates["contrast"] = "soft"
    elif re.search(r"明暗分明|反差强烈|对比强", text):
        updates["contrast"] = "strong"
    if re.search(r"细节清晰|强化细节|刻画细致", text):
        updates["detail"] = "sharp"
    elif re.search(r"简化细节|概括", text):
        updates["detail"] = "soft"

    if not updates:
        return design
    merged = replace(design, **updates)
    base_title = STYLE_BASES[merged.base_style]["title"]
    if merged.medium == "pencil":
        tint_label = PAPER_TINTS[merged.paper_tint][0].replace("纯粹", "").replace("古典", "")
        title = f"{tint_label} · {base_title[:4]}" if merged.paper_tint != "pure" else base_title
    else:
        title = f"{merged.palette_name} · {'水彩' if merged.medium == 'watercolor' else '彩漫'}"
    return replace(merged, title=title)


DESIGN_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "base_style", "title", "summary", "palette_name", "primary_rgb", "accent_rgb",
        "paper_tint", "paper", "chroma", "contrast", "detail", "focus", "texture",
    ],
    "properties": {
        "base_style": {"type": "string", "enum": list(STYLE_BASES)},
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "palette_name": {"type": "string"},
        "primary_rgb": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3},
        "accent_rgb": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3},
        "paper_tint": {"type": "string", "enum": list(PAPER_TINTS)},
        "paper": {"type": "string", "enum": ["open", "full"]},
        "chroma": {"type": "string", "enum": ["muted", "vivid"]},
        "contrast": {"type": "string", "enum": ["soft", "strong"]},
        "detail": {"type": "string", "enum": ["soft", "sharp"]},
        "focus": {"type": "string", "enum": ["portrait", "normal"]},
        "texture": {"type": "string", "enum": ["hatch", "grain", "wet", "dry", "dots", "stripes", "rays"]},
    },
}

LLM_DESIGN_PROMPT = """你是「纸上」人像画室的艺术总监。根据用户的自然语言意境（及可选的上一版设计），自主设计一套和谐、有美感的人像绘画风格方案，严格输出 JSON。
要求：
1. 兼顾素描与设色审美：若用户描述偏向素描/铅笔/炭笔/速写/黑白手稿/旧书插画或静谧克制的单色肖像，优先选素描基底（sketch_artist 清雅画师素描、sketch_line 清朗速写、pencil 浓重炭笔、soft 温润擦笔），并精心搭配 paper_tint（pure 纯白、warm 古典暖米、cool 静谧冷灰、vintage 怀旧旧书页）与 hatch/grain 肌理。
2. 若适合水彩（watercolor 透明水彩、wash 层次水彩）或漫画（comic 复古彩漫、bold 撞色彩漫），可自由调配贴合意境的主辅双色 RGB（primary_rgb 与 accent_rgb，0~255 整数，色彩有美感且避免同色），并用雅致中文命名 palette_name（如“苔绿配旧金”“雾蓝配浅杏”）。
3. 若提供了 previous 上一版方案，在保留用户未提及特质的基础上准确响应本次修改（如排除不要的颜色、调整纸色或浓淡）。
4. title 为 4~8 字自然风格名，summary 为 28 字以内温和画法简述。严禁违背用户明确指定的画种或否定的颜色。"""


def _extract_json_object(raw: str) -> dict | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _design_from_llm_dict(obj: dict, user_text: str) -> AtelierDesign:
    base_style = str(obj.get("base_style", "sketch_artist"))
    if base_style not in STYLE_BASES:
        base_style = "sketch_artist"
    med = STYLE_BASES[base_style]["medium"]
    title = str(obj.get("title") or STYLE_BASES[base_style]["title"]).strip()[:18]
    summary = str(obj.get("summary") or STYLE_BASES[base_style]["summary"]).strip()[:60]
    design = AtelierDesign(
        base_style=base_style,
        title=title or STYLE_BASES[base_style]["title"],
        summary=summary or STYLE_BASES[base_style]["summary"],
        medium=med,
        palette_name=str(obj.get("palette_name") or "").strip()[:16] or None,
        primary_rgb=_clamp_rgb(obj["primary_rgb"]) if isinstance(obj.get("primary_rgb"), list) and len(obj["primary_rgb"]) == 3 else None,
        accent_rgb=_clamp_rgb(obj["accent_rgb"]) if isinstance(obj.get("accent_rgb"), list) and len(obj["accent_rgb"]) == 3 else None,
        paper_tint=str(obj.get("paper_tint") or "pure"),
        paper=str(obj.get("paper") or "") or None,
        chroma=str(obj.get("chroma") or "") or None,
        contrast=str(obj.get("contrast") or "") or None,
        detail=str(obj.get("detail") or "") or None,
        focus=str(obj.get("focus") or "") or None,
        texture=str(obj.get("texture") or "") or None,
    )
    return _apply_text_tweaks(design, user_text)


def _cloud_design(provider: str, text: str, previous: AtelierDesign | None) -> AtelierDesign:
    from .adviser import MODELS as CLOUD_MODELS

    model = CLOUD_MODELS[provider]
    payload_input = json.dumps({
        "text": text,
        "previous": asdict(previous) if previous else None,
    }, ensure_ascii=False)
    if provider == "openai":
        body, _ = _post("responses", {
            "model": model, "store": False, "reasoning": {"effort": "low"},
            "max_output_tokens": 2048, "instructions": LLM_DESIGN_PROMPT, "input": payload_input,
            "text": {"format": {"type": "json_schema", "name": "atelier_design", "strict": True, "schema": DESIGN_SCHEMA}},
        })
        parts = [p["text"] for m in body.get("output", []) if m.get("type") == "message"
                 for p in m.get("content", []) if p.get("type") == "output_text"]
        raw = parts[0] if parts else ""
    elif provider == "deepseek":
        body, _ = post_text("deepseek", "chat/completions", {
            "model": model, "max_tokens": 2048, "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": LLM_DESIGN_PROMPT + "\n严格按此 Schema 输出 JSON：" + json.dumps(DESIGN_SCHEMA, ensure_ascii=False)},
                {"role": "user", "content": payload_input},
            ],
        })
        raw = body["choices"][0]["message"]["content"] or ""
    else:
        body, _ = post_text("gemini", "interactions", {
            "model": model, "store": False, "system_instruction": LLM_DESIGN_PROMPT, "input": payload_input,
            "response_format": {"type": "text", "mime_type": "application/json", "schema": DESIGN_SCHEMA},
            "generation_config": {"thinking_level": "low", "max_output_tokens": 2048},
        })
        parts = [c["text"] for s in body.get("steps", []) if s.get("type") == "model_output"
                 for c in s.get("content", []) if c.get("type") == "text"]
        raw = parts[0] if parts else ""
    parsed = _extract_json_object(raw)
    if not parsed:
        raise ValueError("顾问未返回有效的设计方案")
    return _design_from_llm_dict(parsed, text)


def _local_rule_or_mood_design(text: str, previous: AtelierDesign | None) -> AtelierDesign:
    clean = text.strip()
    if clean in STYLE_BASES:
        return preset_design(clean)
    for preset in QUICK_PRESETS:
        if clean == preset["label"]:
            return preset_design(preset["id"])
    for look_name, (st, direction) in LOOKS.items():
        if look_name in clean:
            p_name = direction.palette if direction.palette and "配" in direction.palette else None
            p_rgb, a_rgb = color_pair(p_name) if p_name else (None, None)
            med = art_medium(st)
            base = "sketch_artist" if st == "pencil" and "画师" in clean else st
            d = AtelierDesign(
                base_style=base, title=look_name, summary=STYLE_BASES[base]["summary"], medium=med,
                palette_name=p_name, primary_rgb=p_rgb, accent_rgb=a_rgb,
                paper=direction.paper, chroma=direction.chroma, contrast=direction.contrast,
                detail=direction.detail, focus=direction.focus, texture=direction.texture,
            )
            return _apply_text_tweaks(d, clean)
    best_score, best_design = 0, None
    for keywords, candidate in MOOD_GALLERY:
        score = sum(2 if kw in clean else 0 for kw in keywords)
        if score > best_score:
            best_score, best_design = score, candidate
    if previous is not None and not _explicit_medium(clean) and best_score < 4:
        return _apply_text_tweaks(previous, clean)
    if best_design is not None:
        return _apply_text_tweaks(best_design, clean)
    med = _explicit_medium(clean)
    if med == "watercolor":
        return _apply_text_tweaks(preset_design("wash" if "浓" in clean or "层次" in clean else "watercolor"), clean)
    if med == "comic":
        return _apply_text_tweaks(preset_design("bold" if "对比" in clean or "霓虹" in clean else "comic"), clean)
    return _apply_text_tweaks(preset_design("sketch_artist"), clean)


def _qwen_design(text: str, previous: AtelierDesign | None, models_dir: Path, qwen_cache: dict) -> AtelierDesign:
    import torch
    from .text_models import encode, local_model

    if "qwen" not in qwen_cache:
        qwen_cache["qwen"] = local_model(models_dir, "cuda" if torch.cuda.is_available() else "cpu")
    tok, model = qwen_cache["qwen"]
    device = str(next(model.parameters()).device)

    prompt = (
        LLM_DESIGN_PROMPT
        + "\n字段枚举：base_style 选 sketch_artist/sketch_line/pencil/soft/watercolor/wash/comic/bold；"
        + "paper_tint 选 pure/warm/cool/vintage；texture 选 hatch/grain/wet/dry/dots/stripes/rays。"
        + f"\n上一版：{json.dumps(asdict(previous), ensure_ascii=False) if previous else '无'}"
        + f"\n用户要求：{text}\n只输出一行合法 JSON 对象："
    )
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, enable_thinking=False, add_generation_prompt=True,
    )
    inputs = tok([rendered], return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model.generate(
            **inputs, max_new_tokens=190, do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    generated = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    parsed = _extract_json_object(generated)
    if parsed:
        try:
            return _design_from_llm_dict(parsed, text)
        except (ValueError, TypeError, KeyError):
            pass
    # BGE 语义向量相似度兜底，确保任何自由中文意境都能稳定匹配最契合的素描或设色方案
    descriptions = [f"{d.title}：{d.summary} {' '.join(kws)}" for kws, d in MOOD_GALLERY]
    vecs = encode(models_dir, "bge", [text, *descriptions], device)
    idx = int((vecs[0] @ vecs[1:].T).argmax())
    base = previous if (previous is not None and not _explicit_medium(text) and "换" not in text) else MOOD_GALLERY[idx][1]
    return _apply_text_tweaks(base, text)


def _legacy_command_for_audit(design: AtelierDesign) -> str:
    if design.medium == "pencil":
        st = "柔和素描" if design.base_style == "soft" else "铅笔素描"
        parts = [st]
        if design.contrast:
            parts.append(label("contrast", design.contrast))
        if design.detail:
            parts.append(label("detail", design.detail))
        if design.texture in ("hatch", "grain"):
            parts.append(label("texture", design.texture))
        return "，".join(parts)
    st = {"watercolor": "透明水彩", "wash": "层次水彩", "comic": "彩色漫画", "bold": "高对比漫画"}[design.base_style]
    parts = [st]
    if design.palette_name and all(p in PIGMENTS for p in design.palette_name.split("配")) and "配" in design.palette_name:
        parts.append(design.palette_name)
    for key in ("paper", "chroma", "contrast", "detail", "focus", "texture"):
        val = getattr(design, key)
        if val:
            parts.append(label(key, val))
    return "，".join(parts)


def _tint_sketch_paper(image: Image.Image, tint_key: str) -> Image.Image:
    if tint_key == "pure" or tint_key not in PAPER_TINTS:
        return image
    tint = np.asarray(PAPER_TINTS[tint_key][1], dtype=np.float32) / 255.0
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    tinted = np.rint(rgb * tint[None, None, :]).clip(0, 255).astype(np.uint8)
    return Image.fromarray(tinted)


def _compose_custom_initial(photo: Image.Image, draft: Image.Image, labels: np.ndarray,
                            design: AtelierDesign) -> Image.Image:
    """19 类语义分割引导的「原照高频结构 + cGAN 明暗先验 + 配方色彩场」融合起稿。"""
    import cv2
    from . import media

    rgb = np.asarray(photo.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    y, x = np.indices((h, w))
    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    cgan = np.asarray(draft.convert("L"), dtype=np.float32) / 255.0

    bg_soft = cv2.GaussianBlur((labels == 0).astype(np.float32), (0, 0), 2.2)
    fg_soft = 1.0 - bg_soft
    skin_soft = cv2.GaussianBlur(np.isin(labels, (1, 8, 9, 17)).astype(np.float32), (0, 0), 2.0)
    feat_soft = cv2.GaussianBlur(np.isin(labels, (2, 3, 4, 5, 6, 7, 10, 11, 12)).astype(np.float32), (0, 0), 1.4)

    local = cv2.GaussianBlur(lum, (0, 0), 1.4)
    broad = cv2.GaussianBlur(lum, (0, 0), 6.5)
    soft_mode = design.contrast == "soft" or design.base_style == "soft"
    strong_mode = design.contrast == "strong" or design.base_style in ("pencil", "bold")
    edge_gain = 1.24 if soft_mode else 1.62
    edge_raw = np.maximum(0.0, np.maximum(broad - local, (local - lum) * edge_gain))

    if design.medium == "pencil":
        bilat_u8 = cv2.bilateralFilter((lum * 255.0).clip(0, 255).astype(np.uint8), 9, 28, 7)
        bilat_lum = bilat_u8.astype(np.float32) / 255.0
        # 皮肤区域融合双边平滑与 cGAN 留白明暗，消除非证件照颈部/饰品模糊灰斑；五官与头发保持原照清晰几何
        skin_tone = 0.64 * bilat_lum + 0.36 * np.maximum(bilat_lum, cgan)
        base_lum = skin_soft * (1.0 - feat_soft) * skin_tone + (1.0 - skin_soft * (1.0 - feat_soft)) * (0.78 * lum + 0.22 * bilat_lum)

        spacing = 6 if design.detail == "sharp" else 8
        hatch1 = ((x + 2.0 * y + (y // 13)) % spacing < 1.55).astype(np.float32)
        hatch2 = ((2.0 * x - y + h) % (spacing + 1) < 1.45).astype(np.float32)
        rng_s = np.random.default_rng(media.SEED)
        grain = rng_s.normal(0.0, 1.0, (h, w)).astype(np.float32)

        bs = design.base_style
        skin_interior = np.clip(skin_soft - feat_soft, 0.0, 1.0)
        clean_edge = edge_raw * (1.0 - 0.55 * skin_interior)
        if bs == "sketch_line":
            line = np.clip((clean_edge - 0.015) * 10.6, 0.0, 1.0)
            dark = np.clip((0.50 - base_lum) * 1.38, 0.0, 1.0)
            ink = np.clip(0.86 * line + 0.28 * hatch1 * dark + 0.16 * dark, 0.0, 1.0)
        elif bs == "soft":
            shade = np.clip((0.79 - (0.64 * base_lum + 0.36 * broad)) * 1.24, 0.0, 1.0)
            line = np.clip((clean_edge - 0.020) * 7.8, 0.0, 1.0)
            ink = np.clip(0.46 * shade + 0.48 * line + 0.18 * hatch1 * shade + 0.025 * np.abs(grain) * shade, 0.0, 1.0)
        elif bs == "pencil" or design.texture == "grain":
            shade = np.clip((0.82 - base_lum) * (1.56 if strong_mode else 1.40), 0.0, 1.0)
            line = np.clip((clean_edge - 0.018) * 10.2, 0.0, 1.0)
            charcoal = np.clip(np.abs(grain) * 0.10 * shade * (1.0 - 0.7 * skin_interior), 0.0, 0.20)
            cross = np.clip(2.0 * shade - 0.84, 0.0, 1.0)
            ink = np.clip(0.54 * shade + 0.76 * line + 0.28 * hatch1 * shade + 0.30 * hatch2 * cross + charcoal, 0.0, 1.0)
        else:
            shade = np.clip((0.75 - base_lum) * (1.48 if strong_mode else 1.34), 0.0, 1.0)
            line = np.clip((clean_edge - 0.018) * 9.2, 0.0, 1.0)
            local_ratio = np.clip(1.0 - lum / (broad + 0.004), 0.0, 1.0) * (1.0 - 0.85 * skin_interior)
            cross = np.clip(2.0 * shade - 0.96, 0.0, 1.0)
            ink = np.clip(
                0.36 * shade + 0.74 * line + 0.15 * local_ratio
                + 0.35 * hatch1 * shade + 0.26 * hatch2 * cross + 0.025 * np.abs(grain) * shade * (1.0 - 0.7 * skin_interior),
                0.0, 1.0,
            )

        if design.detail == "soft":
            ink = cv2.GaussianBlur(ink, (0, 0), 0.75)
        ink *= fg_soft
        max_ink = 0.83 if bs == "soft" else 0.92
        gray_u8 = np.rint(255.0 * (1.0 - ink * max_ink)).clip(0, 255).astype(np.uint8)
        return Image.fromarray(gray_u8).convert("RGB")

    # 双遍保边平滑：去除照片毛孔噪点，同时完整保留眼神、唇线与发束轮廓
    s1 = cv2.bilateralFilter(rgb.clip(0, 255).astype(np.uint8), 9, 32, 7)
    smooth = cv2.bilateralFilter(s1, 9, 32, 7).astype(np.float32)
    s_lum = (0.299 * smooth[:, :, 0] + 0.587 * smooth[:, :, 1] + 0.114 * smooth[:, :, 2]) / 255.0
    s_local = cv2.GaussianBlur(s_lum, (0, 0), 1.4)
    s_broad = cv2.GaussianBlur(s_lum, (0, 0), 6.5)
    smooth_edge = np.maximum(0.0, np.maximum(s_broad - s_local, (s_local - s_lum) * edge_gain))

    left = np.asarray(design.primary_rgb or (33, 159, 215), dtype=np.float32)
    right = np.asarray(design.accent_rgb or (244, 94, 74), dtype=np.float32)
    radius = ((x / w - 0.36) ** 2 + ((y / h - 0.38) * h / w) ** 2) ** 0.5
    bg = bg_soft[:, :, None]

    if design.medium == "comic":
        pattern = media._comic_paper(x, y, design.texture)[:, :, None]
        paper = np.where(pattern, left, right)
        if design.paper == "open":
            paper = np.where((radius < 0.41)[:, :, None], paper, np.array([252.0, 250.0, 245.0], dtype=np.float32))
        if design.focus == "portrait":
            paper = paper * 0.52 + 250.0 * 0.48

        # 温和赛璐珞色阶归并，采用软膝高光压缩避免脸颊过曝惨白
        q_lum = np.floor(s_lum * 5.5 + 0.5) / 5.5
        cel_scale = (0.68 * s_lum + 0.32 * q_lum) / np.maximum(s_lum, 1e-3)
        cel_rgb = smooth * np.clip(cel_scale[:, :, None], 0.80, 1.15)
        cel_rgb = 255.0 * (cel_rgb / 255.0) / (1.0 + 0.08 * np.maximum(0.0, cel_rgb / 255.0 - 0.86))

        # 仅在头发与衣物暗部融入少量漫画主题配色，保持面部肤色干净自然
        non_face = (1.0 - np.clip(skin_soft + feat_soft, 0.0, 1.0))[:, :, None]
        rim_mix = (0.24 if design.base_style == "bold" else 0.15) * non_face * np.clip(0.75 - s_lum, 0.0, 0.75)[:, :, None]
        palette_mid = 0.55 * left + 0.45 * right
        fg_rgb = (1.0 - rim_mix) * cel_rgb + rim_mix * palette_mid

        # 基于平滑亮度的干净漫画墨线：消除脸颊雀斑/噪点碎墨，仅在轮廓、眉眼与发束落墨
        skin_interior = np.clip(skin_soft - feat_soft, 0.0, 1.0)
        clean_comic_edge = smooth_edge * (1.0 - 0.90 * skin_interior)
        ink_mask = np.clip((clean_comic_edge - 0.018) * (11.2 if strong_mode else 9.0), 0.0, 1.0)
        ink_color = left * 0.18 + np.array([18.0, 18.0, 24.0], dtype=np.float32)
        fg_inked = fg_rgb * (1.0 - 0.78 * ink_mask[:, :, None]) + ink_color * (0.78 * ink_mask[:, :, None])
        result = (1.0 - bg) * fg_inked + bg * paper
    else:
        rng = np.random.default_rng(media.SEED)
        field = np.zeros((h, w), dtype=np.float32)
        for scale, weight in ((1, 0.65), (3, 0.25), (9, 0.10)):
            noise = rng.standard_normal((10 * scale, 8 * scale)).astype(np.float32)
            field += weight * cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
        warm = np.clip(x / w * 0.72 + 0.14 + field * 0.28, 0.0, 1.0)[:, :, None]
        pigment = (1.0 - warm) * left + warm * right
        wash = np.clip(0.24 + field * 0.62, 0.0, 0.92)[:, :, None]
        amount = wash
        if design.paper == "open":
            amount = wash * np.clip((0.55 - radius) * 5.2, 0.0, 1.0)[:, :, None]
        elif design.paper == "full":
            amount = 0.42 + 0.54 * wash
        if design.focus == "portrait":
            amount = amount * 0.52
        if design.texture == "wet":
            pooled = cv2.GaussianBlur(amount[:, :, 0], (0, 0), 7)[:, :, None]
            amount = np.clip(pooled + 1.65 * np.abs(amount - pooled), 0.0, 1.0)
        elif design.texture == "dry":
            fibers = rng.standard_normal((h // 2, w // 9)).astype(np.float32)
            gaps = cv2.resize(fibers, (w, h), interpolation=cv2.INTER_CUBIC) > 0.64
            amount = amount * (1.0 - 0.88 * gaps[:, :, None])
        paper = 255.0 - amount * (255.0 - pigment)

        # 清透水彩肤色与水痕调子：不叠加过曝系数，面部保持温润气色，暗部与发束自然渗入主题水色
        surface = np.clip(smooth * 0.93 + 19.0, 0.0, 252.0)
        face_protect = np.clip(skin_soft + feat_soft, 0.0, 1.0)[:, :, None]
        skin_interior = np.clip(skin_soft - feat_soft, 0.0, 1.0)
        base_glaze = 0.32 if design.base_style == "wash" else 0.23
        tint = base_glaze * (1.0 - 0.65 * face_protect) * np.clip(0.92 - s_lum, 0.06, 0.85)[:, :, None] * (0.45 + 0.55 * wash)
        underdraw = 1.0 - 0.22 * np.clip((smooth_edge * (1.0 - 0.75 * skin_interior) - 0.020) * 8.0, 0.0, 1.0)[:, :, None]
        fg_water = ((1.0 - tint) * surface + tint * pigment) * underdraw
        result = bg * paper + (1.0 - bg) * fg_water

    # 温和执行饱和度、明暗与细节偏好，防止多重剪裁过曝
    if design.chroma:
        g_ch = (0.299 * result[:, :, 0] + 0.587 * result[:, :, 1] + 0.114 * result[:, :, 2])[:, :, None]
        sat_k = 0.70 if design.chroma == "muted" else 1.18
        result = g_ch + (result - g_ch) * sat_k
    if design.contrast:
        c_k = 0.90 if design.contrast == "soft" else 1.10
        result = (result - 138.0) * (1.0 + fg_soft[:, :, None] * (c_k - 1.0)) + 138.0
    if design.detail:
        blurred = cv2.GaussianBlur(result, (0, 0), 1.6)
        d_k = -0.35 if design.detail == "soft" else 0.42
        result = result + fg_soft[:, :, None] * (result - blurred) * d_k

    return Image.fromarray(np.rint(result).clip(0, 255).astype(np.uint8))


def _custom_dot_paper(draft: Image.Image, primary: tuple[int, int, int], accent: tuple[int, int, int],
                      photo_labels: np.ndarray, mixed: np.ndarray, direct: np.ndarray,
                      trusted: np.ndarray, locked: np.ndarray) -> np.ndarray:
    import cv2
    from .media import _comic_paper

    a, b = np.asarray(primary, np.float32), np.asarray(accent, np.float32)
    axis = a - b
    denom = float(axis @ axis)
    if denom < 1e-4:
        return np.zeros_like(trusted)
    tone = (np.asarray(draft, np.float32) - b) @ axis / denom
    grid = _comic_paper(*np.indices(tone.shape)[::-1], "dots").astype(np.float32)
    m, p = cv2.blur(tone, (25, 25)), cv2.blur(grid, (25, 25))
    variance = cv2.blur(tone * tone, (25, 25)) - m * m
    covariance = cv2.blur(tone * grid, (25, 25)) - m * p
    scale = np.sqrt(np.maximum(variance * p * (1 - p), 1e-8))
    corr = np.where(variance > 0.01, covariance / scale, 0)
    safe = (photo_labels == 0) & (mixed == 0) & ~locked
    safe = np.asarray(Image.fromarray(safe).filter(ImageFilter.MinFilter(25)), bool)
    allowed = safe & np.isin(direct, [0, 14, 18]) & (corr >= 0.60)
    _, components = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=4)
    border = np.unique(np.concatenate((components[0], components[:, 0], components[:, -1])))
    return allowed & np.isin(components, border) & ~trusted


class _ForwardBrushNet:
    """懒加载已登记的三因子 StructureNet (G1-42) 与正向 Brush (supervised-42)。"""

    def __init__(self, studio_project_root: Path):
        self.project_root = studio_project_root
        self._loaded: tuple | None = None

    def available(self) -> bool:
        s_path = self.project_root / "outputs/experiments/factor-bge-19/G1-42.pt"
        b_path = self.project_root / "outputs/experiments/brush-19/supervised-42.pt"
        return s_path.is_file() and b_path.is_file()

    def predict_strokes(self, base_rgb: np.ndarray, lock: np.ndarray,
                        labels: np.ndarray, goal: HairIntent) -> tuple[np.ndarray, np.ndarray, tuple[Stroke, ...]]:
        import cv2
        import torch
        from torch import nn
        from torch.nn import functional as F
        from .parsing import regions
        from .stroke_data import strokes as decode_strokes
        from .stroke_io import verify
        from .structure import StructureNet, fields as structure_fields

        class _Brush(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.paint = nn.Sequential(
                    nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(),
                    nn.Conv2d(16, 32, (8, 4), (8, 4)), nn.SiLU(),
                    nn.Conv2d(32, 32, 1), nn.SiLU(), nn.Conv2d(32, 5, 1),
                )

            def forward(self, field: torch.Tensor) -> torch.Tensor:
                h_f, w_f = field.shape[-2:]
                yy, xx = torch.meshgrid(
                    torch.arange(4, h_f, 8, device=field.device),
                    torch.arange(2, w_f, 4, device=field.device),
                    indexing="ij",
                )
                centers = torch.stack([xx, yy], -1).to(field).expand(len(field), -1, -1, -1)
                raw = self.paint(field).permute(0, 2, 3, 1)
                length, width, prob = raw[..., 2:].sigmoid().split(1, dim=-1)
                return torch.cat([centers, F.normalize(raw[..., :2], dim=-1), 5 + 11 * length, 1 + 4 * width, prob], -1)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._loaded is None:
            s_path = self.project_root / "outputs/experiments/factor-bge-19/G1-42.pt"
            b_path = self.project_root / "outputs/experiments/brush-19/supervised-42.pt"
            verify(s_path, FACTOR_STRUCTURE_SHA)
            verify(b_path, SUPERVISED_BRUSH_SHA)
            s_net, b_net = StructureNet(), _Brush()
            s_net.load_state_dict(torch.load(s_path, map_location="cpu", weights_only=True))
            b_net.load_state_dict(torch.load(b_path, map_location="cpu", weights_only=True))
            self._loaded = (s_net.to(device).eval(), b_net.to(device).eval())

        s_net, b_net = self._loaded
        hair, parsed_lock, _ = regions(labels, labels)
        head = locate_head(labels, hair)
        if head.side_coverage > 0.08:
            raise ValueError("side_covered")
        lip_y = resolve_hair(HairIntent("唇线", 0, False), head, labels).tip_y
        ear_y = resolve_hair(HairIntent("下巴", 100, True), head, labels).onset_y
        assert ear_y is not None
        allowed = ~(lock | parsed_lock) & np.isin(labels, (0, 8, 9, 13)) & (head.side_distance(labels.shape[1]) >= 0)
        y_idx, x_idx = np.indices(labels.shape)
        gray = np.asarray(Image.fromarray(base_rgb).convert("L"), dtype=np.float32)
        ch = [1.0 - gray / 255.0, hair, allowed, (x_idx - (head.left + head.right) / 2.0) / head.eye_span]
        for ref in (head.eye_y, ear_y, lip_y, head.chin, head.crown):
            ch.append(np.clip((y_idx - ref) / head.eye_span, -2.0, 2.0))
        feat = cv2.resize(np.stack(ch, -1).astype(np.float32), (96, 120), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
        ctrl = torch.tensor([[float(goal.length == "下巴"), goal.wave_pct / 100.0, float(goal.below_ears)]], device=device)
        code = (2.0 * ctrl - 1.0)[..., torch.arange(512, device=device) % 3]

        with torch.inference_mode():
            field = structure_fields(s_net(torch.tensor(feat[None], device=device), code))[0]
            offsets = ((0, 0), (1, 4), (2, 2), (3, 6))
            batch = torch.stack([F.pad(field, (0, dx, 0, dy))[:, dy:, dx:] for dx, dy in offsets])
            slots = b_net(batch).detach().cpu().numpy()

        d_span = head.eye_span
        mask = (allowed & ~lock & (y_idx >= head.crown) & (y_idx < head.chin + 0.23 * d_span)
                & (x_idx > head.left - 0.86 * d_span) & (x_idx < head.right + 0.86 * d_span))
        mass = cv2.resize(field[0].detach().cpu().numpy(), (mask.shape[1], mask.shape[0]))
        shade = (mass * mask)[..., None]
        paper = np.rint(base_rgb * (1.0 - shade) + np.minimum(base_rgb, 124) * shade).astype(np.uint8)
        inside = mask & (mass >= 0.45)

        bank: list[Stroke] = []
        for scene, (dx, dy) in zip(slots, offsets, strict=True):
            for line in decode_strokes(scene):
                pts = tuple(((px + dx) * 4.0, (py + dy) * 4.0) for px, py in line.points)
                mx, my = np.floor(np.mean(pts, axis=0)).astype(int)
                if 0 <= mx < inside.shape[1] and 0 <= my < inside.shape[0] and inside[my, mx]:
                    bank.append(Stroke(f"sh:{len(bank) + 1}", pts, line.width * 1.25, 0.32))
        if not bank:
            raise ValueError("当前侧发区域未生成有效笔迹")
        return paper, inside, tuple(bank)


def _parse_natural_sidehair(text: str) -> HairIntent | None:
    if not re.search(r"两侧|脸侧|脸颊|耳侧|耳畔|鬓边|侧发|耳下|唇线|齐唇|及唇|到下巴|垂到下巴|及颌|留长|留到|延展|短发延长", text):
        if not (re.search(r"头发|发丝|发束|发型", text) and re.search(r"波浪|微卷|大卷|卷发|直发", text)):
            return None
    if re.search(r"局部重绘|扩散重绘|蓬松重绘", text):
        return None
    try:
        return parse_hair(text.replace("，", ","))
    except ValueError:
        pass
    length = "唇线" if re.search(r"唇|齐嘴|短一点|微短", text) else "下巴"
    if re.search(r"不要.*(?:波浪|卷)|别.*(?:波浪|卷)|只要直发|顺直|直发", text):
        wave = 0
    elif re.search(r"轻微|微卷|自然微弯|柔和小卷|一点点弯|轻柔波浪", text):
        wave = 50
    elif m := re.search(r"([0-9]{1,3})%", text):
        wave = max(0, min(100, int(m[1])))
    else:
        wave = 100 if re.search(r"波浪|大卷|卷|打弯", text) else 0
    below_ears = bool(re.search(r"耳下|耳朵下面|过耳", text)) and wave > 0 and length == "下巴"
    return HairIntent(length, wave, below_ears)


def _requests_eye_edit(text: str) -> bool:
    """先排除保护要求，避免把针对眼部的「亮一点」「加高光」套到头发上。"""
    s = re.sub(r"\s+", "", text)
    for lock in EYE_LOCKS:
        s = s.replace(lock, "")
    eyes = r"(?:眼睛|双眼|眼部|眼周|眼神|眼眸|瞳孔|眼白|眼珠|眉眼)"
    s = re.sub(rf"(?:保护|保留|锁住|别动|不要动){eyes}|{eyes}(?:不动|不变|别动|不要动|保持不变)", "", s)
    return bool(re.search(eyes, s))


def _normalize_natural_edit(text: str, current_strokes: int, remaining: int,
                            current_finish: str, background_changed: bool,
                            *, eyes_protected: bool = True) -> str | None:
    """将常见自然口语转为 Studio 规范局部操作，按画稿能力自动附加眉眼保护。"""
    s = text.strip().rstrip("。！!~～")
    eye_suffix = "，眼睛不要动" if eyes_protected else ""
    candidates = (s, f"{s}{eye_suffix}", f"{s}，人物不动{eye_suffix}") if eyes_protected else (s, f"{s}，人物不动")
    for candidate in candidates:
        try:
            req = compile_request(candidate, 0)
            if not req.style and req.operations:
                return candidate
        except ValueError:
            continue

    # 笔触粗细 / 疏密 / 浓淡口语归一（兼容数字前后的空格）
    if m := re.search(r"(?:画细|缩细|变细|细一点|纤细)(?:一点|一些)?\s*(?:([0-9]{1,2})\s*%)?", s):
        if current_strokes == 0:
            return f"头发画{min(28, max(1, remaining))}笔{eye_suffix}"
        pct = m[1]
        return f"发丝画细{pct}%，位置和间距不变{eye_suffix}" if pct else f"发丝再细一点，位置和间距不变{eye_suffix}"
    if m := re.search(r"(?:加粗|画粗|变粗|粗一点|饱满一些)\s*(?:([0-9]{1,2})\s*%)?", s):
        if current_strokes == 0:
            return f"头发画{min(28, max(1, remaining))}笔{eye_suffix}"
        pct = m[1]
        return f"发丝加粗{pct}%，位置和间距不变{eye_suffix}" if pct else f"发丝再粗一点，位置和间距不变{eye_suffix}"
    if m := re.search(r"(?:轻淡|画淡|减淡|下笔轻|淡一点|不要太黑)\s*(?:([0-9]{1,2})\s*%)?", s):
        if current_strokes > 0 and not re.search(r"背景|画纸", s):
            pct = m[1]
            return f"发丝画淡{pct}%{eye_suffix}" if pct else f"发丝再淡一点{eye_suffix}"
    if m := re.search(r"(?:加浓|加深线条|墨色深|下笔重|更浓)(?:一点|一些)?\s*(?:([0-9]{1,2})\s*%)?", s):
        if current_strokes > 0 and not re.search(r"背景|画纸|层次", s):
            pct = m[1]
            return f"发丝加浓{pct}%{eye_suffix}" if pct else f"发丝再浓一点{eye_suffix}"
    if m := re.search(r"(?:加|添|铺|画|多画|加密)(?:一点|一些|一层)?\s*(?:([0-9]{1,3})\s*(?:笔|根|条))?.*?(?:排线|发丝|线条|细线)", s):
        n = int(m[1]) if m[1] else min(28 if current_strokes == 0 else 20, max(1, remaining))
        n = min(n, max(1, remaining))
        verb = "画" if current_strokes == 0 else "再加"
        return f"头发{verb}{n}笔{eye_suffix}"
    if re.search(r"排线更密|排线再密|再密一点|发丝密一点|加密排线", s):
        if current_strokes == 0:
            return f"头发画{min(28, max(1, remaining))}笔{eye_suffix}"
        return f"头发再加{min(20, max(1, remaining))}笔{eye_suffix}"

    # 光泽与跨媒介点染口语归一
    if re.search(r"去掉.*?(?:罩染|光泽|高光|反光|材质|分色|效果)|恢复原发区|回到纯粹笔触", s) and current_finish != "none":
        return f"去掉发束效果{eye_suffix}"
    if re.search(r"水彩罩染|罩一层.*?水彩|头发.*?染一层.*?水|轻罩.*?水彩|轻染.*?水色", s):
        return f"头发水彩罩染{eye_suffix}"
    if re.search(r"金色反光|暖金.*?光|金色高光|发梢.*?金|夕阳金光", s):
        return f"头发增加金色反光{eye_suffix}"
    if re.search(r"光泽|高光|反光|亮一点|提亮发丝|银灰反光", s):
        return f"头发更有光泽{eye_suffix}"
    if re.search(r"漫画分色|赛璐珞|色块分色", s):
        return f"头发漫画分色{eye_suffix}"
    if re.search(r"铅笔排线质感|叠一层铅笔排线", s):
        return f"头发铅笔排线{eye_suffix}"
    if re.search(r"层次|立体感|体积感", s) and re.search(r"发|头", s):
        return f"头发更有层次{eye_suffix}"
    if re.search(r"浓密|密实|丰盈|厚实", s) and re.search(r"发|头", s):
        return f"头发稍微浓密{eye_suffix}"

    # 画纸与背景口语归一
    if re.search(r"恢复原背景|还原背景|恢复.*?原本.*?背景", s) and background_changed:
        return f"恢复原背景{eye_suffix}"
    if re.search(r"背景.*?(?:安静|柔和|弱化|不抢眼|简洁)|弱化底纹", s):
        return f"背景安静一点，人物不动{eye_suffix}"
    if re.search(r"薄荷绿|松石绿", s):
        action = "轻染薄荷绿" if "轻" in s or "淡" in s else "换成薄荷绿"
        return f"背景{action}，人物不动{eye_suffix}"
    if re.search(r"浅蓝|天空蓝|天青|晴空蓝", s) and re.search(r"背景|底色", s):
        return f"背景换成浅蓝色，人物不动{eye_suffix}"
    if re.search(r"留白|退去底色|退干净|纯净白纸|干净白纸|涂白", s) and re.search(r"背景|底色|白纸", s):
        return f"背景留白，人物不动{eye_suffix}"
    if re.search(r"背景.*?(?:暖|暖意)|暖一点的背景|暖调背景", s):
        return f"背景偏暖一点，人物不动{eye_suffix}"
    if re.search(r"背景.*?(?:冷|清冷)|冷一点的背景|冷调背景", s):
        return f"背景偏冷一点，人物不动{eye_suffix}"
    if re.search(r"加网点|铺网点|印刷网点|波普网点", s):
        return f"背景加网点，人物不动{eye_suffix}"
    return None


class Atelier:
    """面向完整应用体验的画室门面，复用 Workshop 的单帧与工程根目录。"""

    def __init__(self, workshop: "Workshop", *, models: Path | None = None):
        self.workshop = workshop
        self.models = models
        self._designs: dict[str, AtelierDesign] = {}
        self._latest_design_id: str | None = None
        self._qwen_cache: dict = {}
        self._sample_cache: dict[int, bytes] = {}
        self._cuhk_loaded = False
        self._inpaint_pipe = None
        self._brush_net = _ForwardBrushNet(Path(__file__).resolve().parents[2])

    def available_samples(self) -> list[dict]:
        base = self.workshop.baseline
        if base is None:
            return []
        found: list[dict] = []
        for idx, (sid, label_text, rel, digest) in enumerate(PUBLIC_SAMPLES):
            p = base.parent / rel
            if p.is_file():
                found.append({"index": idx, "id": sid, "label": label_text, "path": p, "sha256": digest})
        return found

    def sample_portrait_path(self, index: int = 0) -> Path | None:
        samples = self.available_samples()
        if not samples:
            return None
        chosen = samples[index % len(samples)]
        return chosen["path"]

    def sample_portrait_bytes(self, index: int = 0) -> bytes | None:
        from .capture import capture

        samples = self.available_samples()
        if not samples:
            return None
        slot = index % len(samples)
        if slot in self._sample_cache:
            return self._sample_cache[slot]
        item = samples[slot]
        path: Path = item["path"]
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("公开示例人像文件校验不匹配")
        try:
            aligned_img = capture(raw).image
            buf = BytesIO()
            aligned_img.save(buf, "PNG")
            data = buf.getvalue()
        except Exception:
            data = raw
        self._sample_cache[slot] = data
        return data

    def catalog_options(self) -> dict:
        samples = [{"index": i, "id": s["id"], "label": s["label"]} for i, s in enumerate(self.available_samples())]
        return {
            "presets": QUICK_PRESETS,
            "paper_tints": {k: {"label": v[0], "rgb": list(v[1])} for k, v in PAPER_TINTS.items()},
            "has_sample": len(samples) > 0,
            "samples": samples,
        }

    def get_design(self, design_id: str | None) -> AtelierDesign | None:
        if not design_id:
            return None
        return self._designs.get(design_id)

    def design(self, text: str, *, previous_id: str | None = None,
               adviser: str = "rules", decision: str = "off") -> dict:
        clean = text.strip()
        if not 1 <= len(clean) <= 240:
            raise ValueError("请输入 1～240 字的画面想法")
        previous = self._designs.get(previous_id) if previous_id else None
        if previous_id and previous is None:
            raise Refusal("stale_design", "上一份风格设计已更新，请重新确认")

        source = "rules"
        qwen_ready = (
            self.models is not None
            and (self.models / "Qwen3-0.6B/model.safetensors").is_file()
            and (self.models / "bge-small-zh-v1.5/model.safetensors").is_file()
        )
        if clean in STYLE_BASES or any(clean == p["label"] for p in QUICK_PRESETS):
            spec = _local_rule_or_mood_design(clean, previous)
        elif adviser in ("openai", "gemini", "deepseek") and configured(adviser):
            spec = _cloud_design(adviser, clean, previous)
            source = adviser
        elif adviser == "qwen" and qwen_ready and self.models is not None:
            spec = _qwen_design(clean, previous, self.models, self._qwen_cache)
            source = "qwen"
        else:
            spec = _local_rule_or_mood_design(clean, previous)

        audit_info = None
        if decision != "off" and decision in DECISION_MODELS and configured(decision) and previous is None:
            try:
                cmd = _legacy_command_for_audit(spec)
                audit_info = run_decision_audit(clean, decision, cmd)
            except Exception:
                audit_info = None

        did = uuid4().hex
        self._designs[did] = spec
        self._latest_design_id = did
        if len(self._designs) > 48:
            oldest = next(iter(self._designs))
            if oldest != did:
                self._designs.pop(oldest, None)
        return {
            "status": "proposal",
            "design_id": did,
            "source": source,
            "title": spec.title,
            "summary": spec.summary,
            "medium": spec.medium,
            "badges": spec.badges(),
            "dots": spec.dots(),
            "design": asdict(spec),
            "preview_params": spec.preview_params(),
            "audit": audit_info,
        }

    def _ensure_painter_and_pipe(self):
        from diffusers.utils import logging as diff_logging
        from . import media
        from .paint import Painter

        if self.workshop._painter is None:
            if not self.workshop.baseline or not self.workshop.parser:
                raise RuntimeError("未配置本地绘画模型资产")
            self.workshop._painter = Painter(self.workshop.baseline, self.workshop.parser)
        painter = self.workshop._painter
        prev_verbosity = diff_logging.get_verbosity()
        try:
            diff_logging.set_verbosity_error()
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*peft_config.*")
                if painter.pipe is None:
                    assert self.workshop.baseline is not None
                    painter.pipe = media.load_pipeline(self.workshop.baseline)
                if not self._cuhk_loaded and self.workshop.baseline is not None:
                    cuhk_dir = self.workshop.baseline / "outputs/repro-21/lora"
                    if (cuhk_dir / "pytorch_lora_weights.safetensors").is_file():
                        checked(cuhk_dir, "pytorch_lora_weights.safetensors", CUHK_LORA_SHA)
                        painter.pipe.load_lora_weights(
                            str(cuhk_dir), adapter_name="cuhk",
                            weight_name="pytorch_lora_weights.safetensors", local_files_only=True,
                        )
                        painter.pipe.disable_lora()
                        self._cuhk_loaded = True
        finally:
            diff_logging.set_verbosity(prev_verbosity)
        return painter, painter.pipe

    def _ensure_inpaint_pipe(self):
        from diffusers import StableDiffusionInpaintPipeline

        _, pipe = self._ensure_painter_and_pipe()
        if self._inpaint_pipe is None:
            self._inpaint_pipe = StableDiffusionInpaintPipeline.from_pipe(pipe)
            self._inpaint_pipe.set_progress_bar_config(disable=True)
        return self._inpaint_pipe

    def _generate_with_spec(self, photo: Image.Image, draft: Image.Image, labels: np.ndarray,
                            source_meta: dict, spec: AtelierDesign, out_dir: Path,
                            *, parent_work: str | None = None) -> dict:
        import torch
        from . import media
        from .parsing import PARSER_SHA, layer_masks, parse
        from .refinement import EYE_STRENGTH, eye_band, fuse_eyes

        painter, pipe = self._ensure_painter_and_pipe()
        base_cfg = STYLE_BASES[spec.base_style]
        adapter = base_cfg["adapter"]
        if adapter == "cuhk" and not self._cuhk_loaded:
            adapter = base_cfg["fallback_adapter"]

        initial = _compose_custom_initial(photo, draft, labels, spec)
        if spec.medium == "pencil":
            prompt = (
                "a clean black and white hand drawn graphite pencil sketch portrait, "
                "faithful facial likeness, expressive clean eyes, natural hair strokes, clean white drawing paper"
            )
        else:
            prompt = media.PROMPTS[spec.medium]
            if spec.palette_name:
                prompt = prompt.replace("turquoise and coral paint", "harmonious pigments").replace(
                    "vibrant yellow and red background", "graphic background"
                )

        # 基于原照皮肤区实测亮度判断是否无胡须与眼镜，防止扩散先验把阴影/衣领误画成络腮胡或镜框
        neg_extra: list[str] = []
        if not np.any(labels == 3):
            neg_extra.append("glasses, eyeglasses")
        photo_lum = np.asarray(photo.convert("L"), dtype=np.float32) / 255.0
        skin_mask = labels == 1
        if int(skin_mask.sum()) > 400:
            ys = np.flatnonzero(skin_mask.any(axis=1))
            mid_y = int(0.55 * ys[0] + 0.45 * ys[-1])
            upper_skin = skin_mask & (np.arange(labels.shape[0])[:, None] < mid_y)
            lower_skin = skin_mask & (np.arange(labels.shape[0])[:, None] >= mid_y)
            if upper_skin.any() and lower_skin.any():
                if float(photo_lum[upper_skin].mean() - photo_lum[lower_skin].mean()) < 0.16:
                    neg_extra.append("beard, mustache, goatee, facial hair, stubble")
        negative_prompt = media.NEGATIVE + (", " + ", ".join(neg_extra) if neg_extra else "")

        strength = float(base_cfg["strength"])
        steps = int(base_cfg["steps"])
        try:
            pipe.enable_lora()
            pipe.set_adapters([adapter], adapter_weights=[media.WEIGHT])
            image = None
            for candidate_seed in (media.SEED, media.SEED + 7, media.SEED + 19):
                res = pipe(
                    image=initial, prompt=prompt, negative_prompt=negative_prompt,
                    strength=strength, num_inference_steps=steps, guidance_scale=5.2,
                    generator=torch.Generator(device=pipe.device).manual_seed(candidate_seed),
                )
                if not (res.nsfw_content_detected and res.nsfw_content_detected[0]):
                    image = res.images[0]
                    break
            if image is None:
                return {"filtered": True, "artwork": None}
        finally:
            pipe.disable_lora()

        # 眉眼唇核心神态柔和锚定：宽羽化掩膜避免交界痕迹，同时守护眼神光与嘴角神情不发生身份偏移
        core_feat = Image.fromarray((np.isin(labels, (2, 4, 5, 6, 7, 10, 11, 12)).astype(np.uint8) * 255)).filter(
            ImageFilter.GaussianBlur(5.5)
        )
        feat_w = (np.asarray(core_feat, dtype=np.float32)[:, :, None] / 255.0) * (0.24 if spec.medium == "pencil" else 0.20)
        blended_arr = np.rint((1.0 - feat_w) * np.asarray(image, dtype=np.float32) + feat_w * np.asarray(initial, dtype=np.float32))
        image = Image.fromarray(blended_arr.clip(0, 255).astype(np.uint8))

        if spec.medium == "pencil" and spec.paper_tint != "pure":
            image = _tint_sketch_paper(image, spec.paper_tint)

        mix = 0.30 if spec.medium == "comic" else 0.50
        direct = parse(painter.parser, image)
        mixed = parse(painter.parser, Image.blend(photo, image, mix))
        hair, lock, background, info = layer_masks(image, labels, direct, mixed)
        if spec.medium == "comic" and spec.texture == "dots" and spec.paper != "open" and spec.primary_rgb and spec.accent_rgb:
            cand = _custom_dot_paper(image, spec.primary_rgb, spec.accent_rgb, labels, mixed, direct, background, lock)
            if cand.any():
                background = (background | cand) & ~hair & ~lock
        if not info["ready"]:
            # 低噪保真精修与原配准照片严格同坐标：浅金发或疏朗速写在成图解析器下偏亮时，回退至原照安全发区
            safe_photo_hair = np.asarray(
                Image.fromarray((labels == 13).astype(np.uint8)).filter(ImageFilter.MinFilter(5)), dtype=bool
            ) & ~lock & ~background
            if int(safe_photo_hair.sum()) >= int(0.01 * labels.size):
                hair = safe_photo_hair
            else:
                hair = np.zeros_like(hair)
        extra = None

        root_frame = source_meta.get("root_frame_id") or source_meta["frame_id"]
        canvas_source = {
            **source_meta,
            "root_frame_id": root_frame,
            "generator_sha256": WEIGHTS["gan"][1],
            "parser_sha256": PARSER_SHA,
            "region_source": "photo-mix-background-v2",
            "mix": mix,
            "medium": spec.medium,
            "style": base_cfg["legacy_style"],
            "atelier_style": spec.base_style,
            "title": spec.title,
            "usage": "local portrait atelier",
        }
        canvas = Canvas(np.array(image), hair, lock, canvas_source, background, extra)
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out_dir.parent) as tmp:
            work_tmp = Path(tmp) / "work"
            studio = Studio.create(work_tmp, canvas, min_strokes=0)
            photo.save(work_tmp / "aligned.png")
            draft.save(work_tmp / "draft.png")
            Image.fromarray(labels).save(work_tmp / "labels.png")
            meta = {
                "title": spec.title,
                "summary": spec.summary,
                "medium": spec.medium,
                "base_style": spec.base_style,
                "badges": spec.badges(),
                "dots": spec.dots(),
                "design": asdict(spec),
                "root_frame_id": root_frame,
                "parent_work": parent_work,
                "created_at": time.time(),
                "history_depth": 0,
            }
            (work_tmp / "atelier.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            work_tmp.rename(out_dir)

        return {
            "filtered": False,
            "artwork": out_dir.name,
            "title": spec.title,
            "medium": spec.medium,
            "capacity": len(studio.bank),
        }

    def create_from_prepared(self, frame_token_check: str, design_id: str) -> dict:
        spec = self._designs.get(design_id)
        if spec is None:
            raise Refusal("stale_design", "请先选定画风或输入画面意境")
        with self.workshop._lock:
            prepared = self.workshop._current(frame_token_check)
            work_id = uuid4().hex
            out_dir = self.workshop._path(work_id)
            return self._generate_with_spec(prepared.photo, prepared.draft, prepared.labels, prepared.source, spec, out_dir)

    def _read_meta(self, work_dir: Path, studio: Studio) -> dict:
        meta_path = work_dir / "atelier.json"
        if meta_path.is_file():
            return json.loads(meta_path.read_text(encoding="utf-8"))
        src = studio.canvas.source
        st = src.get("atelier_style") or src.get("style") or "pencil"
        spec = preset_design(st if st in STYLE_BASES else "pencil")
        return {
            "title": src.get("title") or spec.title,
            "summary": spec.summary,
            "medium": src.get("medium") or spec.medium,
            "base_style": spec.base_style,
            "badges": spec.badges(),
            "dots": spec.dots(),
            "design": asdict(spec),
            "root_frame_id": src.get("root_frame_id") or src.get("frame_id", ""),
            "parent_work": None,
            "created_at": work_dir.stat().st_mtime,
            "history_depth": 0,
        }

    def _write_meta(self, work_dir: Path, meta: dict) -> None:
        tmp = work_dir / "atelier.json.tmp"
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(work_dir / "atelier.json")

    def list_works(self) -> list[dict]:
        items: list[dict] = []
        if not self.workshop.root.is_dir():
            return items
        for d in self.workshop.root.iterdir():
            if not (d.is_dir() and re.fullmatch(r"[0-9a-f]{32}", d.name) and d.resolve() == d and (d / "project.json").is_file()):
                continue
            try:
                studio = Studio(d)
                st = studio.status()
                meta = self._read_meta(d, studio)
                items.append({
                    "id": d.name,
                    "title": meta["title"],
                    "medium": meta["medium"],
                    "dots": meta.get("dots", ["#2d6a5b", "#f2f0e8"]),
                    "current": st["current"],
                    "root_frame_id": meta.get("root_frame_id", ""),
                    "created_at": float(meta.get("created_at", d.stat().st_mtime)),
                })
            except Exception:
                continue
        items.sort(key=lambda x: x["created_at"], reverse=True)
        return items

    def _atelier_pending(self, work_dir: Path) -> dict | None:
        p = work_dir / "atelier_pending.json"
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def inspect_work(self, name: str) -> dict:
        with self.workshop._lock:
            work_dir = self.workshop._path(name)
            studio = Studio(work_dir)
            st = studio.status()
            base = st["current"]
            layer = st["versions"][base]
            meta = self._read_meta(work_dir, studio)
            a_pending = self._atelier_pending(work_dir)
            s_pending = st["pending"]
            pending_id = a_pending["id"] if a_pending else (s_pending["id"] if s_pending else None)
            pending_summary = a_pending.get("summary") if a_pending else None

            has_source = all((work_dir / f).is_file() for f in ("aligned.png", "draft.png", "labels.png"))
            can_sidehair = False
            if (work_dir / "labels.png").is_file():
                try:
                    with Image.open(work_dir / "labels.png") as im:
                        lbl = np.array(im)
                    can_sidehair = locate_head(lbl, studio.canvas.hair).side_coverage <= 0.08
                except Exception:
                    can_sidehair = False

            root_id = meta.get("root_frame_id")
            siblings = [w for w in self.list_works() if root_id and w["root_frame_id"] == root_id]
            siblings.sort(key=lambda x: x["created_at"])

            history_depth = int(meta.get("history_depth", 0))
            can_undo = (layer["parent"] is not None) or (history_depth > 0)
            return {
                "id": name,
                "title": meta["title"],
                "summary": meta.get("summary", ""),
                "medium": meta["medium"],
                "base_style": meta.get("base_style", "pencil"),
                "badges": meta.get("badges", []),
                "dots": meta.get("dots", []),
                "current": base,
                "history_depth": history_depth,
                "can_undo": can_undo,
                "pending_id": pending_id,
                "pending_summary": pending_summary,
                "has_source": has_source,
                "has_aligned": (work_dir / "aligned.png").is_file(),
                "can_reshape_sidehair": can_sidehair,
                "hair_writable": bool((studio.canvas.hair & ~studio.canvas.lock).any()),
                "has_background": studio.canvas.background is not None and bool((studio.canvas.background & ~studio.canvas.lock).any()),
                "background_changed": layer.get("background", "reset") != "reset",
                "strokes": layer["count"],
                "remaining": st["capacity"] - layer["count"],
                "width_scale": layer["width_scale"],
                "pressure_scale": layer["pressure_scale"],
                "finish": layer.get("finish", "none"),
                "siblings": siblings,
            }

    def layer_image(self, name: str, kind: str = "current", candidate: str | None = None) -> Image.Image:
        with self.workshop._lock:
            work_dir = self.workshop._path(name)
            studio = Studio(work_dir)
            if kind == "aligned":
                path = work_dir / "aligned.png"
                if not path.is_file():
                    return Image.fromarray(studio.current_image())
                with Image.open(path) as im:
                    return im.copy()
            if kind == "candidate":
                a_pending = self._atelier_pending(work_dir)
                if a_pending:
                    if candidate and candidate != a_pending["id"]:
                        raise Refusal("stale_candidate", "试画预览已更新，请重新查看")
                    with Image.open(work_dir / "atelier_preview.png") as im:
                        return im.copy()
                st_pending = studio.status()["pending"]
                if not st_pending or (candidate and candidate != st_pending["id"]):
                    raise Refusal("stale_candidate", "候选已过时或取消，请重新预览")
                with Image.open(studio.root / "preview.png") as im:
                    return im.copy()
            return Image.fromarray(studio.current_image())

    def _stage_canvas_surgery(self, work_dir: Path, studio: Studio, base: int, summary: str,
                              new_base: np.ndarray, new_hair: np.ndarray,
                              new_bank: tuple[Stroke, ...] | None = None,
                              activate_strokes: int = 0,
                              extra_source: dict | None = None) -> dict:
        before = studio.current_image()
        lock = studio.canvas.lock
        safe_base = before.copy()
        safe_base[~lock] = new_base[~lock]
        bank = new_bank if new_bank is not None else studio.bank
        preview_rgb = (
            render(safe_base, bank[:activate_strokes], writable=new_hair & ~lock, highlight=studio.highlight)
            if activate_strokes > 0
            else safe_base
        )
        preview_rgb[lock] = before[lock]
        changed = np.any(preview_rgb != before, axis=2)
        if not changed.any():
            raise Refusal("no_change", "本次调整在画面上没有产生可见变化")

        tok = uuid4().hex
        Image.fromarray(preview_rgb).save(work_dir / "atelier_preview.png")
        staging = {
            "id": tok,
            "base": base,
            "summary": summary,
            "activate_strokes": activate_strokes,
            "changed_pixels": int(changed.sum()),
            "extra_source": extra_source or {},
            "new_bank": [asdict(s) for s in bank] if new_bank is not None else None,
        }
        Image.fromarray(safe_base).save(work_dir / "atelier_new_base.png")
        Image.fromarray(new_hair).save(work_dir / "atelier_new_hair.png")
        (work_dir / "atelier_pending.json").write_text(json.dumps(staging, ensure_ascii=False), encoding="utf-8")
        return {
            "status": "preview",
            "summary": summary,
            "message": summary,
            "candidate": {"id": tok, "checks": {"inside": int(changed.sum()), "outside": 0, "protected": 0}},
        }

    def _clear_atelier_pending(self, work_dir: Path) -> None:
        for fname in ("atelier_pending.json", "atelier_preview.png", "atelier_new_base.png", "atelier_new_hair.png"):
            (work_dir / fname).unlink(missing_ok=True)

    def confirm_any(self, name: str, candidate: str) -> dict:
        with self.workshop._lock:
            work_dir = self.workshop._path(name)
            a_pending = self._atelier_pending(work_dir)
            if a_pending is None:
                studio = Studio(work_dir)
                rev = studio.confirm(candidate)
                return {"confirmed": rev, "current": studio.status()["current"]}

            if a_pending["id"] != candidate:
                raise Refusal("stale_candidate", "试画编号已过期，请重新预览")
            studio = Studio(work_dir)
            if studio.status()["current"] != a_pending["base"]:
                self._clear_atelier_pending(work_dir)
                raise Refusal("stale_revision", "作品版本已改变，请重新试画")

            meta = self._read_meta(work_dir, studio)
            depth = int(meta.get("history_depth", 0)) + 1
            snap_dir = work_dir / ".history" / f"step_{depth}"
            if snap_dir.exists():
                shutil.rmtree(snap_dir)
            snap_dir.mkdir(parents=True)
            for fname in ("project.json", "base.png", "hair.png", "lock.png", "bank.json", "background.png", "paper-candidate.png"):
                if (work_dir / fname).is_file():
                    shutil.copyfile(work_dir / fname, snap_dir / fname)
            for v_png in work_dir.glob("v*.png"):
                shutil.copyfile(v_png, snap_dir / v_png.name)

            with Image.open(work_dir / "atelier_new_base.png") as nb:
                new_base = np.array(nb)
            with Image.open(work_dir / "atelier_new_hair.png") as nh:
                new_hair = np.array(nh).astype(bool)
            bank = (
                tuple(Stroke(s["id"], tuple((px, py) for px, py in s["points"]), s["width"], s["opacity"])
                      for s in a_pending["new_bank"])
                if a_pending["new_bank"] is not None
                else studio.bank
            )
            source = {**studio.canvas.source, **a_pending.get("extra_source", {})}
            new_bg = (studio.canvas.background & ~new_hair) if studio.canvas.background is not None else None
            new_extra = (studio.canvas.paper_candidate & ~new_hair) if studio.canvas.paper_candidate is not None else None
            new_canvas = Canvas(new_base, new_hair, studio.canvas.lock, source, new_bg, new_extra)

            with TemporaryDirectory(dir=work_dir.parent) as tmp:
                rebuilt = Studio.create(Path(tmp) / "rebuilt", new_canvas, min_strokes=0, bank=bank)
                act = int(a_pending.get("activate_strokes", 0))
                if act > 0:
                    p = rebuilt.preview(Plan(0, "build", act))
                    rebuilt.confirm(p["id"])
                for v_png in work_dir.glob("v*.png"):
                    v_png.unlink(missing_ok=True)
                for f in rebuilt.root.iterdir():
                    shutil.copyfile(f, work_dir / f.name)

            self._clear_atelier_pending(work_dir)
            meta["history_depth"] = depth
            self._write_meta(work_dir, meta)
            updated = Studio(work_dir)
            return {"confirmed": updated.status()["current"], "current": updated.status()["current"]}

    def cancel_any(self, name: str, candidate: str) -> dict:
        with self.workshop._lock:
            work_dir = self.workshop._path(name)
            a_pending = self._atelier_pending(work_dir)
            if a_pending is not None:
                if a_pending["id"] != candidate:
                    raise Refusal("stale_candidate", "试画编号不匹配")
                self._clear_atelier_pending(work_dir)
                return {"cancelled": True}
            Studio(work_dir).cancel(candidate)
            return {"cancelled": True}

    def undo_any(self, name: str, base: int) -> dict:
        with self.workshop._lock:
            work_dir = self.workshop._path(name)
            if self._atelier_pending(work_dir) or Studio(work_dir).status()["pending"]:
                raise Refusal("pending", "请先决定保留或放弃当前试画")
            studio = Studio(work_dir)
            st = studio.status()
            if st["current"] != base:
                raise Refusal("stale_revision", "版本已更新，请刷新后重试")
            if st["versions"][base]["parent"] is not None:
                return {"current": studio.undo()}

            meta = self._read_meta(work_dir, studio)
            depth = int(meta.get("history_depth", 0))
            snap_dir = work_dir / ".history" / f"step_{depth}"
            if depth <= 0 or not snap_dir.is_dir():
                raise ValueError("已经回到最初底稿")
            for v_png in work_dir.glob("v*.png"):
                v_png.unlink(missing_ok=True)
            for fname in ("background.png", "paper-candidate.png"):
                (work_dir / fname).unlink(missing_ok=True)
            for f in snap_dir.iterdir():
                shutil.copyfile(f, work_dir / f.name)
            shutil.rmtree(snap_dir, ignore_errors=True)
            meta["history_depth"] = depth - 1
            self._write_meta(work_dir, meta)
            restored = Studio(work_dir)
            return {"current": restored.status()["current"]}

    def _is_restyle_request(self, text: str, current_medium: str) -> bool:
        s = text.strip()
        if re.search(r"局部重绘|只在头发|只给头发|发区.*?罩染|水彩罩染|漫画分色|铅笔排线|背景", s):
            return False
        if current_medium == "pencil" and re.search(r"画纸|纸底|素描纸|旧书页|羊皮纸|纯粹白纸|纯白画纸", s):
            if not re.search(r"水彩|漫画|彩漫|炭笔|速写", s):
                return False
        target = _explicit_medium(s)
        if target and (target != current_medium or re.search(r"换成|改成|重画|画成|演绎|另一版|风格", s)):
            return True
        if any(look in s for look in LOOKS) or any(p["label"] in s for p in QUICK_PRESETS):
            return True
        if re.search(r"换成.*?画风|改成.*?风格|画成一张|重新画成", s):
            return True
        return False

    def act(self, name: str, base: int, text: str, *, adviser: str = "rules") -> dict:
        clean = text.strip()
        if not 1 <= len(clean) <= 240:
            raise ValueError("请输入 1～240 字的修改想法")

        with self.workshop._lock:
            work_dir = self.workshop._path(name)
            studio = Studio(work_dir)
            st = studio.status()
            if st["current"] != base:
                raise Refusal("stale_revision", "作品版本已改变，请基于最新画面操作")
            if self._atelier_pending(work_dir) or st["pending"]:
                raise Refusal("pending", "请先采纳或放弃当前试画预览")
            meta = self._read_meta(work_dir, studio)
            med = meta["medium"]

        if _requests_eye_edit(clean):
            return {"status": "clarify", "message": "暂不支持单独修改眼部，画面未变。可以试试给发丝加高光。"}

        # 1. 整体风格 / 媒介演变（同源派生新作品，不覆盖当前画稿）
        if self._is_restyle_request(clean, med):
            if not all((work_dir / f).is_file() for f in ("aligned.png", "draft.png", "labels.png")):
                return {"status": "clarify", "message": "该早期作品未保存原配准人像，请切至「取景创作」选图画新风格"}
            proposal = self.design(clean, adviser=adviser)
            spec = self._designs[proposal["design_id"]]
            with self.workshop._lock:
                with Image.open(work_dir / "aligned.png") as p_im, Image.open(work_dir / "draft.png") as d_im, Image.open(work_dir / "labels.png") as l_im:
                    photo, draft, labels = p_im.copy(), d_im.copy(), np.array(l_im)
                new_id = uuid4().hex
                out_dir = self.workshop._path(new_id)
                res = self._generate_with_spec(
                    photo, draft, labels, studio.canvas.source, spec, out_dir, parent_work=name,
                )
            if res["filtered"]:
                return {"status": "refused", "message": "这次风格转换触发了安全过滤，原作品完好保留"}
            return {
                "status": "restyle",
                "artwork": res["artwork"],
                "title": res["title"],
                "medium": res["medium"],
                "message": f"已按「{res['title']}」演绎新画稿，可在下方画卷随时切回原版",
            }

        # 2. 素描整纸色温调节（古典暖米纸 / 怀旧书页 / 静谧冷灰 / 纯粹白纸）
        if med == "pencil" and re.search(r"暖米|古典.*?纸|旧书页|羊皮纸|冷灰.*?纸|纯粹白纸|纯白画纸", clean):
            tint = "warm" if re.search(r"暖米|古典", clean) else (
                "vintage" if re.search(r"旧书|羊皮", clean) else (
                    "cool" if "冷灰" in clean else "pure"
                )
            )
            with self.workshop._lock:
                studio = Studio(work_dir)
                cur = studio.current_image()
                gray = np.asarray(Image.fromarray(cur).convert("L"), dtype=np.float32)
                # 归一化回纯净纸底再乘目标纸色，保证多次换纸色也不发暗浑浊
                p96 = max(210.0, float(np.percentile(gray, 96)))
                clean_gray = np.clip(gray / p96 * 255.0, 0, 255)
                target_rgb = np.asarray(PAPER_TINTS[tint][1], dtype=np.float32) / 255.0
                recolored = np.rint(clean_gray[:, :, None] * target_rgb[None, None, :]).clip(0, 255).astype(np.uint8)
                return self._stage_canvas_surgery(
                    work_dir, studio, base,
                    f"已换用{PAPER_TINTS[tint][0]}底调，保留原有笔触与眉眼神态",
                    recolored, studio.canvas.hair, activate_strokes=0,
                )

        # 3. 引导式局部扩散重绘（或已有长发时的发型质感重绘）
        hair_goal = _parse_natural_sidehair(clean)
        wants_inpaint = bool(
            re.search(
                r"局部重绘|重绘.*?(?:头发|发束|发丝|发型|发区)|(?:头发|发束|发型).*?(?:重画|重绘|蓬松|飘逸)",
                clean,
            )
        )

        if hair_goal is not None and not wants_inpaint:
            with self.workshop._lock:
                studio = Studio(work_dir)
                if not (work_dir / "labels.png").is_file():
                    return {"status": "clarify", "message": "当前画稿缺少面部解剖分区，暂不支持重塑侧发轮廓"}
                with Image.open(work_dir / "labels.png") as im:
                    labels = np.array(im)
                current_rgb = studio.current_image()
                try:
                    if self._brush_net.available():
                        paper_rgb, inside, bank = self._brush_net.predict_strokes(
                            current_rgb, studio.canvas.lock, labels, hair_goal,
                        )
                    else:
                        prop = propose_hair(Canvas(current_rgb, studio.canvas.hair, studio.canvas.lock, studio.canvas.source), labels)
                        geom = resolve_hair(hair_goal, prop.anchors, labels)
                        guided = draw_guide(current_rgb, prop, geom)
                        inside = prop.mask & ~studio.canvas.lock
                        bank = hair_candidates(guided, inside, 2026, limit=180)
                        paper_rgb = guided
                    head_anchors = locate_head(labels, studio.canvas.hair)
                    desc = f"两侧头发延展至{hair_goal.length}，{'耳下起' if hair_goal.below_ears else ''}{'顺直发束' if hair_goal.wave_pct == 0 else f'自然波浪（{len(bank)} 笔可继续调细或点染）'}"
                    return self._stage_canvas_surgery(
                        work_dir, studio, base, desc, paper_rgb, inside | studio.canvas.hair,
                        new_bank=bank, activate_strokes=len(bank),
                        extra_source={"sidehair": asdict(head_anchors)},
                    )
                except ValueError as exc:
                    if str(exc) == "side_covered":
                        wants_inpaint = True
                    else:
                        return {"status": "clarify", "message": f"侧发造型提示：{exc}"}

        if wants_inpaint:
            import cv2
            import torch
            from . import media

            with self.workshop._lock:
                studio = Studio(work_dir)
                current_rgb = studio.current_image()
                lock = studio.canvas.lock
                writable_hair = studio.canvas.hair & ~lock
                initial_arr = current_rgb.copy()
                if (work_dir / "labels.png").is_file() and hair_goal is not None:
                    with Image.open(work_dir / "labels.png") as im:
                        labels = np.array(im)
                    try:
                        prop = propose_hair(Canvas(current_rgb, studio.canvas.hair, lock, studio.canvas.source), labels)
                        geom = resolve_hair(hair_goal, prop.anchors, labels)
                        initial_arr = draw_guide(current_rgb, prop, geom)
                        writable_hair = (prop.mask | studio.canvas.hair) & ~lock
                    except ValueError:
                        pass
                if int(writable_hair.sum()) < 240:
                    return {"status": "clarify", "message": "当前可重绘的头发区域过小，适合直接用笔触排线或换整体风格"}

                inpaint_pipe = self._ensure_inpaint_pipe()
                base_cfg = STYLE_BASES.get(meta.get("base_style", "pencil"), STYLE_BASES["pencil"])
                adapter = "fs2k-1" if med == "pencil" else base_cfg["adapter"]
                wavy = bool(re.search(r"波浪|卷|蓬松", clean))
                style_prompt = {
                    "pencil": (
                        "black and white graphite sketch portrait of an adult, kind expression, natural face, "
                        + ("flowing wavy dark hair strands, " if wavy else "clean natural dark hair strands, ")
                        + "soft light, delicate pencil shading, on white paper"
                    ),
                    "watercolor": (
                        "a delicate watercolor portrait of an adult, kind expression, natural face, front view, "
                        "soft flowing hair washes, translucent brush marks on white paper"
                    ),
                    "comic": (
                        "a vintage pop art color comic book portrait of an adult, kind expression, natural face, "
                        "front view, clean black ink hair outlines, cel shaded hair locks"
                    ),
                }[med]
                inpaint_input = Image.fromarray(initial_arr)
                if med == "pencil":
                    g_arr = np.asarray(inpaint_input.convert("L"), dtype=np.float32)
                    p96 = max(210.0, float(np.percentile(g_arr, 96)))
                    clean_g = np.clip(g_arr / p96 * 255.0, 0, 255).astype(np.uint8)
                    inpaint_input = Image.fromarray(clean_g).convert("RGB")

                try:
                    inpaint_pipe.enable_lora()
                    inpaint_pipe.set_adapters([adapter], adapter_weights=[media.WEIGHT])
                    gen_rgb = None
                    for candidate_seed in (media.SEED, media.SEED + 7, media.SEED + 19):
                        res = inpaint_pipe(
                            image=inpaint_input,
                            mask_image=Image.fromarray(writable_hair).convert("L"),
                            prompt=style_prompt, negative_prompt=media.NEGATIVE,
                            height=SIZE[1], width=SIZE[0],
                            strength=0.60, num_inference_steps=28, guidance_scale=media.GUIDANCE,
                            generator=torch.Generator(device=inpaint_pipe.device).manual_seed(candidate_seed),
                        )
                        if not (res.nsfw_content_detected and res.nsfw_content_detected[0]):
                            gen_rgb = np.array(res.images[0])
                            break
                    if gen_rgb is None:
                        return {"status": "refused", "message": "本次局部重绘未生成可展示画面，原画未受影响"}
                finally:
                    inpaint_pipe.disable_lora()

                if med == "pencil":
                    tint = meta.get("design", {}).get("paper_tint", "pure")
                    gen_rgb = np.array(_tint_sketch_paper(Image.fromarray(gen_rgb), tint))

                alpha = np.minimum(cv2.distanceTransform(writable_hair.astype(np.uint8), cv2.DIST_L2, 5) / 9.0, 1.0)[..., None]
                merged = np.rint((1.0 - alpha) * current_rgb + alpha * gen_rgb).astype(np.uint8)
                safe_merged = write_region(current_rgb, merged, writable_hair, lock)
                new_bank = hair_candidates(safe_merged, writable_hair, 2026)
                return self._stage_canvas_surgery(
                    work_dir, studio, base,
                    "已完成发区局部重绘并锁住五官神态，滑动画面可对比重绘前后细节",
                    safe_merged, writable_hair, new_bank=new_bank, activate_strokes=0,
                )

        # 4. 标准显式图层精修（笔触粗细/疏密/轻重、光泽与跨媒罩染、背景氛围）
        layer_info = st["versions"][base]
        has_eye_lock = studio.eyes_protected()
        normalized = _normalize_natural_edit(
            clean,
            current_strokes=layer_info["count"],
            remaining=st["capacity"] - layer_info["count"],
            current_finish=layer_info.get("finish", "none"),
            background_changed=layer_info.get("background", "reset") != "reset",
            eyes_protected=has_eye_lock,
        )
        if normalized is None and (
            (adviser in ("openai", "gemini", "deepseek") and configured(adviser))
            or (adviser == "qwen" and self.models is not None and (self.models / "Qwen3-0.6B/model.safetensors").is_file())
        ):
            normalized = self._llm_normalize_edit(
                adviser, clean,
                current_strokes=layer_info["count"],
                remaining=st["capacity"] - layer_info["count"],
                current_finish=layer_info.get("finish", "none"),
                eyes_protected=has_eye_lock,
            )
        target_cmd = normalized or clean
        result = self.workshop.preview(name, base, target_cmd)
        if result["status"] == "preview":
            notes = result.get("design") or []
            result["summary"] = " ".join(notes) if notes else "局部试画已就绪，拖动画面滑块对比前后细节"
        return result

    def _llm_normalize_edit(self, provider: str, text: str, *,
                            current_strokes: int, remaining: int, current_finish: str,
                            eyes_protected: bool = True) -> str | None:
        from .adviser import MODELS as CLOUD_MODELS

        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["command"],
            "properties": {"command": {"type": "string"}},
        }
        eye_note = "末尾自动加上“，眼睛不要动”。" if eyes_protected else ""
        sys_prompt = (
            "将用户的局部改画口语转译为一句画室可执行短令（不适用则返回空字符串）："
            f"当前已有发丝 {current_strokes} 笔（还可加 {remaining} 笔），当前材质 {current_finish}。"
            "可选句式：头发画25笔 / 头发再加20笔 / 发丝画细35%，位置和间距不变 / 发丝加粗20% / 发丝画淡25% / "
            "头发更有层次 / 头发更有光泽 / 头发增加金色反光 / 头发水彩罩染 / 头发漫画分色 / 去掉发束效果 / "
            "背景安静一点，人物不动 / 背景留白，人物不动 / 背景轻染薄荷绿，人物不动 / 恢复原背景。"
            f"{eye_note}仅输出 JSON {{\"command\": \"...\"}}。"
        )
        try:
            if provider == "qwen" and self.models is not None:
                import torch
                from .text_models import local_model

                if "qwen" not in self._qwen_cache:
                    self._qwen_cache["qwen"] = local_model(self.models, "cuda" if torch.cuda.is_available() else "cpu")
                tok, q_model = self._qwen_cache["qwen"]
                device = str(next(q_model.parameters()).device)
                rendered = tok.apply_chat_template(
                    [{"role": "user", "content": sys_prompt + "\n用户原话：" + text}],
                    tokenize=False, enable_thinking=False, add_generation_prompt=True,
                )
                inputs = tok([rendered], return_tensors="pt").to(device)
                with torch.inference_mode():
                    out = q_model.generate(**inputs, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
                raw = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            else:
                model = CLOUD_MODELS[provider]
                if provider == "openai":
                    body, _ = _post("responses", {
                        "model": model, "store": False, "reasoning": {"effort": "low"}, "max_output_tokens": 1024,
                        "instructions": sys_prompt, "input": text,
                        "text": {"format": {"type": "json_schema", "name": "edit_cmd", "strict": True, "schema": schema}},
                    })
                    parts = [p["text"] for m in body.get("output", []) if m.get("type") == "message"
                             for p in m.get("content", []) if p.get("type") == "output_text"]
                    raw = parts[0] if parts else ""
                elif provider == "deepseek":
                    body, _ = post_text("deepseek", "chat/completions", {
                        "model": model, "max_tokens": 1024, "response_format": {"type": "json_object"},
                        "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": text}],
                    })
                    raw = body["choices"][0]["message"]["content"] or ""
                else:
                    body, _ = post_text("gemini", "interactions", {
                        "model": model, "store": False, "system_instruction": sys_prompt, "input": text,
                        "response_format": {"type": "text", "mime_type": "application/json", "schema": schema},
                        "generation_config": {"thinking_level": "low", "max_output_tokens": 1024},
                    })
                    parts = [c["text"] for s in body.get("steps", []) if s.get("type") == "model_output"
                             for c in s.get("content", []) if c.get("type") == "text"]
                    raw = parts[0] if parts else ""
            parsed = _extract_json_object(raw)
            cmd = str(parsed.get("command", "")).strip() if parsed else ""
            if cmd and eyes_protected and "眼睛" not in cmd:
                cmd = f"{cmd}，眼睛不要动"
            if cmd:
                compile_request(cmd, 0)
                return cmd
        except Exception:
            return None
        return None
