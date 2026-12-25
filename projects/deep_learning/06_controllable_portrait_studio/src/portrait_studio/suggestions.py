"""上下文与图像状态感知的多维推荐气泡引擎（默认协同 OpenAI，带二字能力微标签与全算子可执行对齐）。"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import TYPE_CHECKING

from .atelier import (
    AtelierDesign,
    _extract_json_object,
    _normalize_natural_edit,
    _parse_natural_sidehair,
    _requests_eye_edit,
)
from .language import _post, configured, post_text

if TYPE_CHECKING:
    from .atelier import Atelier


FORBIDDEN_EDIT_RE = re.compile(r"[{}<>]|戴帽|礼帽|眼镜|墨镜|胡须|胡子|改嘴|嘴角|微笑|张嘴|闭眼|睁眼|改眼|耳环|项链")

CATEGORY_TAGS: dict[str, str] = {
    "sketch": "素描",
    "watercolor": "水彩",
    "comic": "漫画",
    "mood": "意境",
    "tweak": "微调",
    "shape": "侧发",
    "inpaint": "重绘",
    "stroke": "笔触",
    "luster": "光泽",
    "glaze": "罩染",
    "backdrop": "纸底",
    "restyle": "换风",
}


CREATE_POOLS: dict[str, list[dict[str, str]]] = {
    "sketch": [
        {"category": "sketch", "tag": "素描", "text": "像旧书页里安静的铅笔肖像，线条清朗，多留一点干净白纸"},
        {"category": "sketch", "tag": "素描", "text": "古典暖米纸上的温柔素描，笔触轻柔克制"},
        {"category": "sketch", "tag": "素描", "text": "明暗深邃一点的炭笔素描，突出眉眼立体神态"},
        {"category": "sketch", "tag": "素描", "text": "冬日清晨一样清冽干净的冷灰纸铅笔手稿"},
        {"category": "sketch", "tag": "素描", "text": "写生本上利落灵动的清朗速写，留出通透纸面"},
    ],
    "watercolor": [
        {"category": "watercolor", "tag": "水彩", "text": "雨后森林般清透的松绿水彩，笔触松弛多留白"},
        {"category": "watercolor", "tag": "水彩", "text": "暮色湿画水彩，柔和的灰紫与暖杏黄交融"},
        {"category": "watercolor", "tag": "水彩", "text": "带一点干笔飞白肌理的清透青蓝水彩人像"},
        {"category": "watercolor", "tag": "水彩", "text": "晨光里淡雅通透的暖茶色水彩，边缘自然晕开"},
    ],
    "comic": [
        {"category": "comic", "tag": "漫画", "text": "复古画报感撞色漫画，松绿配朱红，铺上细腻印刷网点"},
        {"category": "comic", "tag": "漫画", "text": "夜晚街机霓虹感的赛璐珞彩漫，靛蓝配玫红，墨线鲜明"},
        {"category": "comic", "tag": "漫画", "text": "清爽明快的夏日插画感漫画，琥珀黄配海蓝，干净利落"},
        {"category": "comic", "tag": "漫画", "text": "高对比波普风格彩色漫画，线条干练，背景带复古斜纹"},
    ],
    "mood": [
        {"category": "mood", "tag": "意境", "text": "一张像秋天傍晚一样安静的画，有一点怀旧，不要太鲜艳"},
        {"category": "mood", "tag": "意境", "text": "像老电影夜雨里温和怀旧的暗绿与旧金光影"},
        {"category": "mood", "tag": "意境", "text": "春日微风里明朗轻盈的人像，眼神柔和清澈"},
        {"category": "mood", "tag": "意境", "text": "雨后初晴般干净清透的画面，带着一点水汽与呼吸感"},
    ],
    "tweak_pencil": [
        {"category": "tweak", "tag": "微调", "text": "换用微暖的古典暖米素描纸，线条再轻柔一点"},
        {"category": "tweak", "tag": "微调", "text": "加强一点明暗对比与炭粉颗粒感，让眉眼更立体"},
        {"category": "tweak", "tag": "微调", "text": "线条再清朗利落一些，四周多留出纯净白纸"},
        {"category": "tweak", "tag": "微调", "text": "换成静谧冷灰纸底，保持当前细腻排线质感"},
    ],
    "tweak_watercolor": [
        {"category": "tweak", "tag": "微调", "text": "保留当前水色意境，颜色再淡雅克制一点并多留白"},
        {"category": "tweak", "tag": "微调", "text": "加一点干笔飞白的纸纹肌理，让笔触更松弛"},
        {"category": "tweak", "tag": "微调", "text": "把主色调往温暖的秋叶琥珀色偏一点，其余感觉不变"},
        {"category": "tweak", "tag": "微调", "text": "换成偏松绿与薄荷的清新水色，保持通透呼吸感"},
    ],
    "tweak_comic": [
        {"category": "tweak", "tag": "微调", "text": "保留漫画墨线，把撞色改得柔和复古一点，不要太刺眼"},
        {"category": "tweak", "tag": "微调", "text": "背景换成复古波普网点并留出人物周围呼吸感"},
        {"category": "tweak", "tag": "微调", "text": "增强赛璐珞光影反差，让轮廓墨线更干练利落"},
        {"category": "tweak", "tag": "微调", "text": "换成松绿配暖金的复古画报配色，保持漫画质感"},
    ],
}


def _pick_rotating(pool: list[dict[str, str]], count: int, turn: int, exclude: set[str]) -> list[dict[str, str]]:
    filtered = [item for item in pool if item["text"] not in exclude]
    if not filtered:
        filtered = pool
    n = len(filtered)
    start = (turn * max(1, count)) % n
    ordered = filtered[start:] + filtered[:start]
    chosen = [dict(it) for it in ordered[:count]]
    for item in chosen:
        exclude.add(item["text"])
    return chosen


def _curated_create_suggestions(current_design: AtelierDesign | None, history: list[str], turn: int) -> list[dict[str, str]]:
    used = {h.strip() for h in history}
    med = current_design.medium if current_design is not None else "pencil"
    tweak_key = f"tweak_{med}" if f"tweak_{med}" in CREATE_POOLS else "tweak_pencil"

    items: list[dict[str, str]] = []
    items.extend(_pick_rotating(CREATE_POOLS["sketch"], 1, turn, used))
    items.extend(_pick_rotating(CREATE_POOLS["watercolor"], 1, turn, used))
    items.extend(_pick_rotating(CREATE_POOLS["comic"], 1, turn, used))
    items.extend(_pick_rotating(CREATE_POOLS["mood"], 1, turn, used))
    items.extend(_pick_rotating(CREATE_POOLS[tweak_key], 1, turn, used))
    return items[:5]


def _available_edit_slots(state: dict) -> dict[str, dict[str, str]]:
    """根据当前画稿实时状态枚举全部合法可执行算子槽位，供本地轮换与大模型精准对齐。"""
    med = state["medium"]
    strokes = int(state["strokes"])
    remaining = int(state["remaining"])
    finish = state["finish"]
    can_sidehair = bool(state["can_reshape_sidehair"])
    hair_ok = bool(state["hair_writable"])
    bg_ok = bool(state["has_background"])
    bg_changed = bool(state["background_changed"])
    has_source = bool(state["has_source"])

    slots: dict[str, dict[str, str]] = {}

    if can_sidehair:
        slots["sidehair_chin_wave"] = {
            "category": "shape", "tag": "侧发",
            "text": "两侧头发留到下巴，从耳下开始自然波浪",
            "command": "两侧头发留到下巴，从耳下开始自然波浪",
        }
        slots["sidehair_lip_curl"] = {
            "category": "shape", "tag": "侧发",
            "text": "两侧添上齐唇的轻柔微卷",
            "command": "两侧添上齐唇的轻柔微卷",
        }
        slots["sidehair_straight"] = {
            "category": "shape", "tag": "侧发",
            "text": "两侧头发顺着脸侧留长成干净直发",
            "command": "两侧头发顺着脸侧留长成干净直发",
        }
    if hair_ok:
        slots["hair_inpaint"] = {
            "category": "inpaint", "tag": "重绘",
            "text": "局部重绘头发，锁住五官让发束更蓬松柔顺",
            "command": "局部重绘头发，让发束纹理更蓬松柔顺",
        }

    if hair_ok:
        if strokes == 0 and remaining > 0:
            n_init = min(28, remaining)
            default_txt = "顺着发束添一层细腻的铅笔排线" if med == "pencil" else f"顺着发束勾勒 {n_init} 笔灵动发丝"
            slots["stroke_build"] = {
                "category": "stroke", "tag": "笔触",
                "text": default_txt,
                "command": f"头发画{n_init}笔",
            }
        elif strokes > 0:
            slots["stroke_thin"] = {
                "category": "stroke", "tag": "笔触",
                "text": "把刚才这些发丝画细 35%，位置和间距不变",
                "command": "发丝画细35%，位置和间距不变",
            }
            slots["stroke_lighten"] = {
                "category": "stroke", "tag": "笔触",
                "text": "下笔再轻淡 25%，让发丝线条更温和",
                "command": "发丝画淡25%",
            }
            slots["stroke_bold"] = {
                "category": "stroke", "tag": "笔触",
                "text": "发丝稍微加粗 25%，位置和间距保持不变",
                "command": "发丝加粗25%，位置和间距不变",
            }
            slots["stroke_darken"] = {
                "category": "stroke", "tag": "笔触",
                "text": "发丝墨色加浓 25%，增强排线神采",
                "command": "发丝加浓25%",
            }
            if remaining >= 12:
                n_add = min(20, remaining)
                slots["stroke_densify"] = {
                    "category": "stroke", "tag": "笔触",
                    "text": f"排线再密一点，多加 {n_add} 笔细发丝",
                    "command": f"头发再加{n_add}笔",
                }

    if hair_ok:
        slots["luster_depth"] = {
            "category": "luster", "tag": "光泽",
            "text": "加深发束的明暗立体层次",
            "command": "头发更有层次",
        }
        slots["luster_shine"] = {
            "category": "luster", "tag": "光泽",
            "text": "给发丝提亮一点清透的柔和光泽",
            "command": "头发更有光泽",
        }
        slots["luster_fullness"] = {
            "category": "luster", "tag": "光泽",
            "text": "让发束质感更丰盈浓密一些",
            "command": "头发稍微浓密",
        }
        if med == "pencil":
            slots["glaze_watercolor"] = {
                "category": "glaze", "tag": "罩染",
                "text": "只在素描头发上轻罩一层透明水彩",
                "command": "头发水彩罩染",
            }
        else:
            slots["luster_gold"] = {
                "category": "luster", "tag": "光泽",
                "text": "给发梢添一点温暖的金色反光",
                "command": "头发增加金色反光",
            }
            slots["glaze_cel"] = {
                "category": "glaze", "tag": "罩染",
                "text": "给发束加上鲜明的赛璐珞漫画分色",
                "command": "头发漫画分色",
            }
            if med == "watercolor":
                slots["glaze_graphite"] = {
                    "category": "glaze", "tag": "罩染",
                    "text": "在发束上叠一层干练的铅笔排线质感",
                    "command": "头发铅笔排线",
                }
        if finish != "none":
            slots["luster_clear"] = {
                "category": "luster", "tag": "光泽",
                "text": "去掉发束材质效果，回到纯粹笔触",
                "command": "去掉发束效果",
            }

    if med == "pencil":
        slots["paper_warm"] = {
            "category": "backdrop", "tag": "纸底",
            "text": "换成柔和的古典暖米色素描纸",
            "command": "换成柔和的古典暖米色素描纸",
        }
        slots["paper_vintage"] = {
            "category": "backdrop", "tag": "纸底",
            "text": "换用带年代感的怀旧旧书页纸底",
            "command": "换用带年代感的怀旧旧书页纸底",
        }
        slots["paper_cool"] = {
            "category": "backdrop", "tag": "纸底",
            "text": "换用清冽安静的冷灰素描纸",
            "command": "换用清冽安静的冷灰素描纸",
        }
        if bg_ok:
            slots["paper_pure"] = {
                "category": "backdrop", "tag": "纸底",
                "text": "把背景退干净，留出纯粹白纸",
                "command": "换成纯粹白纸",
            }
    elif bg_ok:
        if bg_changed:
            slots["bg_reset"] = {
                "category": "backdrop", "tag": "纸底",
                "text": "恢复画作原本的背景设色",
                "command": "恢复原背景",
            }
        slots["bg_quiet"] = {
            "category": "backdrop", "tag": "纸底",
            "text": "背景安静一点，弱化底纹衬出人物",
            "command": "背景安静一点，人物不动",
        }
        slots["bg_mint"] = {
            "category": "backdrop", "tag": "纸底",
            "text": "背景轻染一层清透的薄荷绿",
            "command": "背景轻染薄荷绿，人物不动",
        }
        slots["bg_blue"] = {
            "category": "backdrop", "tag": "纸底",
            "text": "背景换成清透干净的浅蓝色",
            "command": "背景换成浅蓝色，人物不动",
        }
        slots["bg_warm"] = {
            "category": "backdrop", "tag": "纸底",
            "text": "让背景色调偏暖一点，更有余晖感",
            "command": "背景偏暖一点，人物不动",
        }
        slots["bg_dots"] = {
            "category": "backdrop", "tag": "纸底",
            "text": "给背景铺上复古漫画印刷网点",
            "command": "背景加网点，人物不动",
        }
        slots["bg_white"] = {
            "category": "backdrop", "tag": "纸底",
            "text": "退去背景底色，留出干净白纸",
            "command": "背景留白，人物不动",
        }

    if has_source:
        if med == "pencil":
            slots["restyle_watercolor"] = {
                "category": "restyle", "tag": "换风",
                "text": "用同一张神态演绎秋日傍晚的暖调水彩",
                "command": "用同一张神态演绎一版秋日傍晚的暖调水彩",
            }
            slots["restyle_comic"] = {
                "category": "restyle", "tag": "换风",
                "text": "换成松绿配朱红的复古画报彩漫",
                "command": "换成松绿配朱红的复古画报彩漫",
            }
        elif med == "watercolor":
            slots["restyle_sketch"] = {
                "category": "restyle", "tag": "换风",
                "text": "把这幅画改成安静细腻的画师铅笔素描",
                "command": "把这幅画改成安静细腻的画师铅笔素描",
            }
            slots["restyle_comic"] = {
                "category": "restyle", "tag": "换风",
                "text": "换成复古撞色印刷网点彩漫",
                "command": "换成复古撞色印刷网点彩漫",
            }
        else:
            slots["restyle_sketch"] = {
                "category": "restyle", "tag": "换风",
                "text": "把这幅画改成古典暖米纸上的温柔铅笔手稿",
                "command": "换成古典暖米纸上的温柔铅笔手稿",
            }
            slots["restyle_watercolor"] = {
                "category": "restyle", "tag": "换风",
                "text": "换成雨后森林般清透留白的水彩",
                "command": "换成雨后森林般清透留白的水彩",
            }

    return slots


def _curated_edit_suggestions(state: dict, history: list[str], turn: int) -> list[dict[str, str]]:
    used = {h.strip() for h in history}
    slots = _available_edit_slots(state)
    groups: list[list[dict[str, str]]] = [
        [v for k, v in slots.items() if k.startswith(("sidehair_", "hair_inpaint"))],
        [v for k, v in slots.items() if k.startswith("stroke_")],
        [v for k, v in slots.items() if k.startswith(("glaze_", "luster_"))],
        [v for k, v in slots.items() if k.startswith(("paper_", "bg_"))],
        [v for k, v in slots.items() if k.startswith("restyle_")],
    ]
    items: list[dict[str, str]] = []
    for group in groups:
        if group:
            items.extend(_pick_rotating(group, 1, turn, used))
    return items[:5]


def _verify_edit_bubble(text: str, state: dict, atelier: "Atelier") -> str | None:
    """预检一条编辑推荐短句，确保用户点击或微调后必定命中合法可执行分支。"""
    s = text.strip()
    if not 4 <= len(s) <= 48 or FORBIDDEN_EDIT_RE.search(s):
        return None
    if state["has_source"] and atelier._is_restyle_request(s, state["medium"]):
        return "restyle"
    if state["medium"] == "pencil" and re.search(r"暖米|古典.*?纸|旧书页|羊皮纸|冷灰.*?纸|纯粹白纸|纯白画纸", s):
        return "backdrop"
    if state["can_reshape_sidehair"] and _parse_natural_sidehair(s) is not None:
        return "shape"
    if state["hair_writable"] and re.search(r"局部重绘|重绘.*?(?:头发|发束|发丝|发型|发区)|蓬松柔顺", s):
        return "inpaint"
    norm = _normalize_natural_edit(
        s,
        current_strokes=int(state["strokes"]),
        remaining=int(state["remaining"]),
        current_finish=state["finish"],
        background_changed=bool(state["background_changed"]),
    )
    if norm is None:
        return None
    if "背景" in norm:
        return "backdrop" if state["has_background"] else None
    if any(w in norm for w in ("水彩罩染", "漫画分色", "铅笔排线")):
        return "glaze" if state["hair_writable"] else None
    if any(w in norm for w in ("金色反光", "更有光泽", "更有层次", "稍微浓密", "去掉发束效果")):
        return "luster" if state["hair_writable"] else None
    return "stroke" if state["hair_writable"] else None


CREATE_SUGGEST_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "minItems": 5,
            "maxItems": 5,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["category", "text"],
                "properties": {
                    "category": {"type": "string", "enum": ["sketch", "watercolor", "comic", "mood", "tweak"]},
                    "text": {"type": "string"},
                },
            },
        }
    },
}

EDIT_SUGGEST_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "minItems": 4,
            "maxItems": 5,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["slot", "text"],
                "properties": {
                    "slot": {"type": "string"},
                    "text": {"type": "string"},
                },
            },
        }
    },
}


def _invoke_llm_json(adviser: str, prompt: str, user_payload: str, schema: dict,
                     models_dir: Path | None, qwen_cache: dict) -> dict | None:
    raw = ""
    if adviser in ("openai", "gemini", "deepseek") and configured(adviser):
        from .adviser import MODELS as CLOUD_MODELS

        model = CLOUD_MODELS[adviser]
        if adviser == "openai":
            body, _ = _post("responses", {
                "model": model, "store": False, "reasoning": {"effort": "low"},
                "max_output_tokens": 2048, "instructions": prompt, "input": user_payload,
                "text": {"format": {"type": "json_schema", "name": "suggestions", "strict": True, "schema": schema}},
            })
            parts = [p["text"] for m in body.get("output", []) if m.get("type") == "message"
                     for p in m.get("content", []) if p.get("type") == "output_text"]
            raw = parts[0] if parts else ""
        elif adviser == "deepseek":
            body, _ = post_text("deepseek", "chat/completions", {
                "model": model, "max_tokens": 2048, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": user_payload}],
            })
            raw = body["choices"][0]["message"]["content"] or ""
        else:
            body, _ = post_text("gemini", "interactions", {
                "model": model, "store": False, "system_instruction": prompt, "input": user_payload,
                "response_format": {"type": "text", "mime_type": "application/json", "schema": schema},
                "generation_config": {"thinking_level": "low", "max_output_tokens": 2048},
            })
            parts = [c["text"] for s in body.get("steps", []) if s.get("type") == "model_output"
                     for c in s.get("content", []) if c.get("type") == "text"]
            raw = parts[0] if parts else ""
    elif adviser == "qwen" and models_dir is not None and (models_dir / "Qwen3-0.6B/model.safetensors").is_file():
        import torch
        from .text_models import local_model

        if "qwen" not in qwen_cache:
            qwen_cache["qwen"] = local_model(models_dir, "cuda" if torch.cuda.is_available() else "cpu")
        tok, model = qwen_cache["qwen"]
        device = str(next(model.parameters()).device)
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": prompt + "\n状态：" + user_payload + "\n只输出 JSON："}],
            tokenize=False, enable_thinking=False, add_generation_prompt=True,
        )
        inputs = tok([rendered], return_tensors="pt").to(device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=240, do_sample=True, temperature=0.75, top_p=0.9, pad_token_id=tok.eos_token_id)
        raw = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    return _extract_json_object(raw)


def _infer_create_category(raw_cat: str, txt: str) -> str:
    if raw_cat in ("sketch", "watercolor", "comic", "mood", "tweak"):
        return raw_cat
    if re.search(r"漫画|彩漫|赛璐珞|网点|波普", txt):
        return "comic"
    if re.search(r"水彩|水色|湿画|晕染", txt):
        return "watercolor"
    if re.search(r"素描|铅笔|炭笔|速写|擦笔", txt):
        return "sketch"
    if re.search(r"保留|当前|再淡|再细|换用.*?纸|多留", txt):
        return "tweak"
    return "mood"


def build_suggestions(atelier: "Atelier", *, mode: str, artwork: str | None = None,
                      design_id: str | None = None, history: list[str] | None = None,
                      adviser: str = "rules", turn: int = 0, use_llm: bool = False) -> dict:
    hist = [h.strip() for h in (history or []) if isinstance(h, str) and h.strip()][-6:]

    if mode == "create":
        cur_design = atelier.get_design(design_id)
        curated = _curated_create_suggestions(cur_design, hist, turn)
        if not use_llm or adviser == "rules":
            return {"mode": "create", "source": "curated", "items": curated}
        try:
            prompt = (
                "你是「纸上」人像画室的艺术指导搭档。根据当前预览画风与对话记录，生成 5 条自然、富有画面感、可直接点击执行的中文画风灵感短句（每条 12~26 字）。\n"
                "5 条必须一对一覆盖以下 5 个维度（严禁提及戴帽/戴眼镜/改五官表情）：\n"
                "1. sketch（素描）：铅笔素描、深邃炭笔、清朗钢笔速写或古典暖米/冷灰纸手稿；\n"
                "2. watercolor（水彩）：清透留白水彩、暮色湿画晕染或干笔飞白水彩；\n"
                "3. comic（漫画）：复古撞色印刷网点彩漫、高对比赛璐珞波普漫画或清爽插画彩漫；\n"
                "4. mood（意境）：不直接点名画种，用季节/时间/电影光影描述抽象情绪意境（如“像秋天傍晚一样安静怀旧，不要太鲜艳”）；\n"
                "5. tweak（微调）：承接 current_style，对当前画风做一步自然微调（如换纸底色温、多留白纸、调整彩度浓淡或笔触粗细肌理）。\n"
                "不要重复 recent_history 中已用过的句子，输出 JSON {\"items\": [{\"category\": \"...\", \"text\": \"...\"}]}。"
            )
            ctx = {
                "current_style": cur_design.title if cur_design else "清雅画师素描",
                "current_medium": cur_design.medium if cur_design else "pencil",
                "current_badges": cur_design.badges() if cur_design else ["画师素描"],
                "recent_history": hist[-4:],
                "variation_turn": turn,
            }
            parsed = _invoke_llm_json(
                adviser, prompt, json.dumps(ctx, ensure_ascii=False),
                CREATE_SUGGEST_SCHEMA, atelier.models, atelier._qwen_cache,
            )
            raw_items = parsed.get("items", []) if isinstance(parsed, dict) else []
            valid: list[dict[str, str]] = []
            seen = set(hist)
            used_cats: set[str] = set()
            for it in raw_items:
                if not isinstance(it, dict):
                    continue
                txt = str(it.get("text", "")).strip()
                if not (6 <= len(txt) <= 46) or txt in seen or FORBIDDEN_EDIT_RE.search(txt):
                    continue
                cat = _infer_create_category(str(it.get("category", "")), txt)
                valid.append({"category": cat, "tag": CATEGORY_TAGS[cat], "text": txt})
                seen.add(txt)
                used_cats.add(cat)

            for fallback in curated:
                if len(valid) >= 5:
                    break
                if fallback["text"] not in seen and (fallback["category"] not in used_cats or len(valid) < 5):
                    valid.append(fallback)
                    seen.add(fallback["text"])
                    used_cats.add(fallback["category"])
            return {"mode": "create", "source": adviser, "items": valid[:5]}
        except Exception:
            return {"mode": "create", "source": "curated", "items": curated}

    if not artwork:
        return {"mode": "edit", "source": "curated", "items": _curated_create_suggestions(None, hist, turn)}

    state = atelier.inspect_work(artwork)
    slots = _available_edit_slots(state)
    curated_edit = _curated_edit_suggestions(state, hist, turn)
    if not use_llm or adviser == "rules" or not slots:
        return {"mode": "edit", "source": "curated", "items": curated_edit}

    try:
        slot_menu = {
            k: {"tag": v["tag"], "meaning": v["text"]}
            for k, v in slots.items()
        }
        prompt = (
            "你是「纸上」作品画室的精修导师。根据当前画作状态与 available_slots（当前合法可执行算子表），挑选 5 个互补维度（优先覆盖：侧发/重绘、笔触、光泽/罩染、纸底、换风），"
            "为每个选中的 slot 撰写一句自然、温润、有绘画美感的中文引导短句 text（10~25 字）。\n"
            "要求：\n"
            "- slot 必须严格取自 available_slots 的键名；\n"
            "- text 要忠实表达该 slot 的具体绘画动作（若 slot 含精确比例或方向，如画细/加粗/轻淡/留到下巴/齐唇微卷/暖米纸/水彩罩染/赛璐珞分色/薄荷绿/网点/换风，须自然体现，不可篡改为改五官表情或戴配饰）；\n"
            "- 不要重复 recent_history 中已执行过的原话。\n"
            "输出 JSON {\"items\": [{\"slot\": \"...\", \"text\": \"...\"}]}。"
        )
        ctx = {
            "artwork_title": state["title"],
            "medium": state["medium"],
            "strokes": state["strokes"],
            "remaining": state["remaining"],
            "finish": state["finish"],
            "recent_history": hist[-4:],
            "variation_turn": turn,
            "available_slots": slot_menu,
        }
        parsed = _invoke_llm_json(
            adviser, prompt, json.dumps(ctx, ensure_ascii=False),
            EDIT_SUGGEST_SCHEMA, atelier.models, atelier._qwen_cache,
        )
        raw_items = parsed.get("items", []) if isinstance(parsed, dict) else []
        verified: list[dict[str, str]] = []
        seen = set(hist)
        used_tags: set[str] = set()
        for it in raw_items:
            if not isinstance(it, dict):
                continue
            slot_key = str(it.get("slot", "")).strip()
            txt = str(it.get("text", "")).strip()
            if not (5 <= len(txt) <= 46) or txt in seen or FORBIDDEN_EDIT_RE.search(txt) or _requests_eye_edit(txt):
                continue
            direct_cat = _verify_edit_bubble(txt, state, atelier)
            if slot_key in slots:
                meta = slots[slot_key]
                cat = meta["category"]
                tag = meta["tag"]
                # 若自然改写句已可直接无损通过预检则直接用原句（便于微调），否则绑定该槽位规范动作确保 100% 命中
                cmd = txt if direct_cat == cat else meta["command"]
                verified.append({"category": cat, "tag": tag, "text": txt, "command": cmd})
                seen.add(txt)
                used_tags.add(tag)
            elif direct_cat is not None:
                tag = CATEGORY_TAGS.get(direct_cat, "精修")
                verified.append({"category": direct_cat, "tag": tag, "text": txt, "command": txt})
                seen.add(txt)
                used_tags.add(tag)

        for fallback in curated_edit:
            if len(verified) >= 5:
                break
            if fallback["text"] not in seen and (fallback["tag"] not in used_tags or len(verified) < 4):
                verified.append(fallback)
                seen.add(fallback["text"])
                used_tags.add(fallback["tag"])
        return {"mode": "edit", "source": adviser, "items": verified[:5]}
    except Exception:
        return {"mode": "edit", "source": "curated", "items": curated_edit}
