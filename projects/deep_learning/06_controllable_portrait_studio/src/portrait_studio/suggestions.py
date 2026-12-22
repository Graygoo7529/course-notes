"""上下文与图像状态感知的多维推荐气泡引擎（兼顾素描与设色、抽象意境与精细技法，带可执行预检）。"""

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
)
from .language import _post, configured, post_text

if TYPE_CHECKING:
    from .atelier import Atelier


CREATE_POOLS: dict[str, list[dict[str, str]]] = {
    "sketch": [
        {"category": "sketch", "text": "像旧书页里安静的铅笔肖像，线条清朗，多留一点干净白纸"},
        {"category": "sketch", "text": "古典暖米纸上的温柔素描，笔触轻柔克制"},
        {"category": "sketch", "text": "明暗深邃一点的炭笔素描，突出眉眼立体神态"},
        {"category": "sketch", "text": "冬日清晨一样清冽干净的冷灰纸铅笔手稿"},
        {"category": "sketch", "text": "写生本上利落灵动的清朗速写，留出通透纸面"},
        {"category": "sketch", "text": "安静柔和的擦笔素描，光影朦胧不刺眼"},
    ],
    "mood": [
        {"category": "mood", "text": "一张像秋天傍晚一样安静的画，有一点怀旧，不要太鲜艳"},
        {"category": "mood", "text": "像老电影夜雨里温和怀旧的暗绿与旧金光影"},
        {"category": "mood", "text": "春日微风里明朗轻盈的人像，眼神柔和清澈"},
        {"category": "mood", "text": "安静耐看的杂志插画感，让第一眼自然落在人物神态上"},
        {"category": "mood", "text": "雨后初晴般干净清透的画面，带着一点水汽与呼吸感"},
    ],
    "color": [
        {"category": "color", "text": "雨后森林般清透的松绿水彩，笔触松弛多留白"},
        {"category": "color", "text": "暮色水彩，柔和的灰紫与暖杏黄交融，不要太鲜艳"},
        {"category": "color", "text": "复古画报感撞色漫画，松绿配朱红，铺上细腻网点"},
        {"category": "color", "text": "夜晚街机霓虹感的撞色漫画，靛蓝配玫红，明暗鲜明"},
    ],
    "refine_sketch": [
        {"category": "sketch", "text": "换用微暖的古典暖米素描纸，线条再柔和一点"},
        {"category": "sketch", "text": "改成炭粉颗粒更饱满的深邃炭笔素描，加强光影反差"},
        {"category": "sketch", "text": "线条更清朗利落一些，纸面保持纯净白底"},
        {"category": "color", "text": "保留这份安静气质，试试换成淡雅留白的透明水彩"},
    ],
    "refine_color": [
        {"category": "mood", "text": "颜色再克制淡雅一点，多留些白纸突出人物"},
        {"category": "color", "text": "换成偏松绿与薄荷的清新色调，其余感觉保持不变"},
        {"category": "color", "text": "带一点干笔飞白的纸纹肌理，色彩更通透"},
        {"category": "sketch", "text": "褪去色彩，试试画成干净细腻的画师铅笔素描"},
    ],
}


def _pick_rotating(pool: list[dict[str, str]], count: int, turn: int, exclude: set[str]) -> list[dict[str, str]]:
    filtered = [item for item in pool if item["text"] not in exclude]
    if not filtered:
        filtered = pool
    n = len(filtered)
    start = (turn * max(1, count)) % n
    ordered = filtered[start:] + filtered[:start]
    chosen = ordered[:count]
    for item in chosen:
        exclude.add(item["text"])
    return chosen


def _curated_create_suggestions(current_design: AtelierDesign | None, history: list[str], turn: int) -> list[dict[str, str]]:
    used = {h.strip() for h in history}
    items: list[dict[str, str]] = []
    if current_design is not None and history:
        if current_design.medium == "pencil":
            items.extend(_pick_rotating(CREATE_POOLS["refine_sketch"], 2, turn, used))
            items.extend(_pick_rotating(CREATE_POOLS["mood"], 1, turn, used))
            items.extend(_pick_rotating(CREATE_POOLS["sketch"], 1, turn + 1, used))
        else:
            items.extend(_pick_rotating(CREATE_POOLS["refine_color"], 2, turn, used))
            items.extend(_pick_rotating(CREATE_POOLS["mood"], 1, turn, used))
            items.extend(_pick_rotating(CREATE_POOLS["sketch"], 1, turn, used))
        return items[:4]

    items.extend(_pick_rotating(CREATE_POOLS["sketch"], 2, turn, used))
    items.extend(_pick_rotating(CREATE_POOLS["mood"], 1, turn, used))
    items.extend(_pick_rotating(CREATE_POOLS["color"], 1, turn, used))
    return items[:4]


def _curated_edit_suggestions(state: dict, history: list[str], turn: int) -> list[dict[str, str]]:
    used = {h.strip() for h in history}
    med = state["medium"]
    strokes = int(state["strokes"])
    remaining = int(state["remaining"])
    finish = state["finish"]
    can_sidehair = bool(state["can_reshape_sidehair"])
    hair_ok = bool(state["hair_writable"])
    bg_ok = bool(state["has_background"])
    bg_changed = bool(state["background_changed"])
    has_source = bool(state["has_source"])

    items: list[dict[str, str]] = []

    # 1. 形状或局部重绘层
    shape_pool: list[dict[str, str]] = []
    if can_sidehair:
        shape_pool.extend([
            {"category": "shape", "text": "两侧头发留到下巴，从耳下开始自然波浪"},
            {"category": "shape", "text": "两侧添上齐唇的轻柔微卷"},
            {"category": "shape", "text": "两侧头发顺着脸侧留长成干净直发"},
        ])
    if hair_ok:
        shape_pool.extend([
            {"category": "shape", "text": "局部重绘头发，让发束纹理更蓬松柔顺"},
            {"category": "shape", "text": "局部重绘发区，让笔触过渡更松弛自然"},
        ])
    if shape_pool:
        items.extend(_pick_rotating(shape_pool, 1, turn, used))

    # 2. 精细笔触与排线层
    stroke_pool: list[dict[str, str]] = []
    if hair_ok:
        if strokes == 0 and remaining > 0:
            if med == "pencil":
                stroke_pool.extend([
                    {"category": "stroke", "text": "顺着发束添一层细腻的铅笔排线"},
                    {"category": "stroke", "text": "给头发铺 30 笔清朗的发丝线条"},
                ])
            else:
                stroke_pool.extend([
                    {"category": "stroke", "text": "顺着发束勾勒 28 笔灵动发丝"},
                    {"category": "stroke", "text": "给头发添一层细腻的发丝笔触"},
                ])
        elif strokes > 0:
            stroke_pool.extend([
                {"category": "stroke", "text": "把刚才这些发丝画细 35%，位置和间距不变"},
                {"category": "stroke", "text": "下笔再轻淡 25%，让线条更温和"},
            ])
            if remaining >= 15:
                stroke_pool.append({"category": "stroke", "text": "排线再密一点，多加 20 笔细发丝"})
    if stroke_pool:
        items.extend(_pick_rotating(stroke_pool, 1, turn, used))

    # 3. 表面光泽与跨媒介点染层
    luster_pool: list[dict[str, str]] = []
    if hair_ok:
        if finish != "none":
            luster_pool.append({"category": "luster", "text": "去掉发束材质效果，回到纯粹笔触"})
        if med == "pencil":
            luster_pool.extend([
                {"category": "luster", "text": "加深发束的明暗立体层次"},
                {"category": "luster", "text": "给发丝提亮一点柔和的银灰光泽"},
                {"category": "luster", "text": "只在素描头发上轻罩一层透明水彩"},
            ])
        elif med == "watercolor":
            luster_pool.extend([
                {"category": "luster", "text": "给发丝添一点清透的柔和光泽"},
                {"category": "luster", "text": "加深头发的水色明暗层次"},
                {"category": "luster", "text": "发梢带一点温暖的金色反光"},
            ])
        else:
            luster_pool.extend([
                {"category": "luster", "text": "给头发加上鲜明的暖金色高光"},
                {"category": "luster", "text": "强化发束的漫画光影层次"},
            ])
    if luster_pool:
        items.extend(_pick_rotating(luster_pool, 1, turn, used))

    # 4. 画纸底调与背景呼吸感层
    bg_pool: list[dict[str, str]] = []
    if med == "pencil":
        bg_pool.extend([
            {"category": "backdrop", "text": "换成柔和的古典暖米色素描纸"},
            {"category": "backdrop", "text": "换用带年代感的怀旧旧书页纸底"},
        ])
        if bg_ok:
            bg_pool.append({"category": "backdrop", "text": "把背景退干净，留出纯粹白纸"})
    elif bg_ok:
        if bg_changed:
            bg_pool.append({"category": "backdrop", "text": "恢复画作原本的背景设色"})
        bg_pool.extend([
            {"category": "backdrop", "text": "背景安静一点，弱化底纹衬出人物"},
            {"category": "backdrop", "text": "背景轻染一层清透的薄荷绿"},
            {"category": "backdrop", "text": "退去背景底色，留出干净白纸"},
        ])
    if bg_pool:
        items.extend(_pick_rotating(bg_pool, 1, turn, used))

    # 5. 整体风格 / 媒介流转（素描与彩稿双向互通）
    if has_source:
        restyle_pool: list[dict[str, str]] = (
            [
                {"category": "restyle", "text": "用同一张神态演绎一版秋日傍晚的暖调水彩"},
                {"category": "restyle", "text": "换成松绿配朱红的复古画报彩漫"},
                {"category": "restyle", "text": "改成明暗深邃的浓重炭笔肖像"},
            ]
            if med == "pencil"
            else [
                {"category": "restyle", "text": "把这幅画改成安静细腻的画师铅笔素描"},
                {"category": "restyle", "text": "换成古典暖米纸上的温柔铅笔手稿"},
                {"category": "restyle", "text": "换成雨后森林般清透留白的水彩" if med == "comic" else "换成复古撞色印刷网点彩漫"},
            ]
        )
        items.extend(_pick_rotating(restyle_pool, 1, turn, used))

    return items[:5]


def _verify_edit_bubble(text: str, state: dict, atelier: "Atelier") -> str | None:
    """预检一条编辑推荐短句，确保用户点击后必定命中合法可执行分支。"""
    s = text.strip()
    if not 4 <= len(s) <= 48:
        return None
    if state["has_source"] and atelier._is_restyle_request(s, state["medium"]):
        return "restyle"
    if state["medium"] == "pencil" and re.search(r"暖米|古典.*?纸|旧书页|羊皮纸|冷灰.*?纸|纯粹白纸|纯白画纸", s):
        return "backdrop"
    if state["can_reshape_sidehair"] and _parse_natural_sidehair(s) is not None:
        return "shape"
    if state["hair_writable"] and re.search(r"局部重绘|重绘.*?(?:头发|发束|发丝|发型)|蓬松柔顺", s):
        return "shape"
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
    if any(w in norm for w in ("水彩罩染", "金色反光", "更有光泽", "更有层次", "稍微浓密", "漫画分色", "去掉发束效果")):
        return "luster" if state["hair_writable"] else None
    return "stroke" if state["hair_writable"] else None


SUGGEST_SCHEMA: dict = {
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
                "required": ["category", "text"],
                "properties": {
                    "category": {"type": "string", "enum": ["sketch", "mood", "color", "shape", "stroke", "luster", "backdrop", "restyle"]},
                    "text": {"type": "string"},
                },
            },
        }
    },
}


def _llm_generate_bubbles(adviser: str, mode: str, context_summary: dict,
                          models_dir: Path | None, qwen_cache: dict) -> list[dict[str, str]]:
    prompt = (
        "你是「纸上」人像画室的创作灵感搭档。根据当前画室上下文，生成 4~5 条自然、优美、可直接点击执行的中文绘画引导短句（每条 10~26 字），输出 JSON {\"items\": [{\"category\": \"...\", \"text\": \"...\"}]}。\n"
    )
    if mode == "create":
        prompt += (
            "当前在【取景创作】新画阶段。必须兼顾：\n"
            "- sketch（1~2条）：自然的铅笔素描/炭笔肖像/旧书暖纸速写风格描述；\n"
            "- mood（1~2条）：富有画面感与情绪的抽象意境（如秋日傍晚怀旧、清透晨雾等）；\n"
            "- color（1条）：水彩或复古撞色漫画设计。\n"
            "不要重复最近已说过的句子。"
        )
    else:
        prompt += (
            "当前在【作品画室】连续精修阶段。根据作品状态均衡覆盖可用维度（严禁提修改五官表情或戴配饰）：\n"
            "- shape：仅 can_reshape_sidehair 为真时可提“两侧头发留到下巴，耳下开始自然波浪/齐唇微卷”，或 hair_writable 为真时提“局部重绘头发，让发束更蓬松柔顺”；\n"
            "- stroke：strokes==0 时提“顺着发束添一层细腻排线”，strokes>0 时提“把刚才这些发丝画细35%，位置和间距不变”或“排线再密一点”；\n"
            "- luster：提“加深发束明暗层次”“给发丝添一点柔和光泽”“头发水彩罩染”或“发梢带一点金色反光”；\n"
            "- backdrop：素描可提“换成古典暖米素描纸/留出纯粹白纸”，彩稿可提“背景安静一点，弱化底纹”或“背景轻染薄荷绿”；\n"
            "- restyle：提“把这幅画改成安静细腻的铅笔素描”或“换成暖调透明水彩”。\n"
        )
    user_payload = json.dumps(context_summary, ensure_ascii=False)

    raw = ""
    if adviser in ("openai", "gemini", "deepseek") and configured(adviser):
        from .adviser import MODELS as CLOUD_MODELS

        model = CLOUD_MODELS[adviser]
        if adviser == "openai":
            body, _ = _post("responses", {
                "model": model, "store": False, "reasoning": {"effort": "low"},
                "max_output_tokens": 2048, "instructions": prompt, "input": user_payload,
                "text": {"format": {"type": "json_schema", "name": "suggestions", "strict": True, "schema": SUGGEST_SCHEMA}},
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
                "response_format": {"type": "text", "mime_type": "application/json", "schema": SUGGEST_SCHEMA},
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
            out = model.generate(**inputs, max_new_tokens=200, do_sample=True, temperature=0.75, top_p=0.9, pad_token_id=tok.eos_token_id)
        raw = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    parsed = _extract_json_object(raw)
    if not parsed or not isinstance(parsed.get("items"), list):
        return []
    return [
        {"category": str(it.get("category", "mood")), "text": str(it.get("text", "")).strip()}
        for it in parsed["items"]
        if isinstance(it, dict) and str(it.get("text", "")).strip()
    ]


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
            ctx = {
                "current_style": cur_design.title if cur_design else None,
                "current_medium": cur_design.medium if cur_design else None,
                "recent_history": hist[-3:],
                "variation_turn": turn,
            }
            generated = _llm_generate_bubbles(adviser, "create", ctx, atelier.models, atelier._qwen_cache)
            valid: list[dict[str, str]] = []
            seen = set(hist)
            for item in generated:
                txt = item["text"]
                if 6 <= len(txt) <= 46 and txt not in seen and not re.search(r"[{}<>]|戴帽|眼镜|改嘴|改眼", txt):
                    cat = item["category"] if item["category"] in ("sketch", "mood", "color") else (
                        "sketch" if re.search(r"素描|铅笔|炭笔|速写", txt) else "mood"
                    )
                    valid.append({"category": cat, "text": txt})
                    seen.add(txt)
            for fallback in curated:
                if len(valid) >= 4:
                    break
                if fallback["text"] not in seen:
                    valid.append(fallback)
                    seen.add(fallback["text"])
            has_sketch = any(v["category"] == "sketch" or re.search(r"素描|铅笔|炭笔|速写", v["text"]) for v in valid)
            if not has_sketch and valid:
                sketch_fb = next((c for c in curated if c["category"] == "sketch"), CREATE_POOLS["sketch"][0])
                valid[-1] = sketch_fb
            return {"mode": "create", "source": adviser, "items": valid[:5]}
        except Exception:
            return {"mode": "create", "source": "curated", "items": curated}

    if not artwork:
        return {"mode": "edit", "source": "curated", "items": _curated_create_suggestions(None, hist, turn)}

    state = atelier.inspect_work(artwork)
    curated_edit = _curated_edit_suggestions(state, hist, turn)
    if not use_llm or adviser == "rules":
        return {"mode": "edit", "source": "curated", "items": curated_edit}

    try:
        ctx = {
            "medium": state["medium"],
            "title": state["title"],
            "strokes": state["strokes"],
            "remaining": state["remaining"],
            "finish": state["finish"],
            "can_reshape_sidehair": state["can_reshape_sidehair"],
            "hair_writable": state["hair_writable"],
            "has_background": state["has_background"],
            "has_source": state["has_source"],
            "recent_history": hist[-3:],
            "variation_turn": turn,
        }
        generated = _llm_generate_bubbles(adviser, "edit", ctx, atelier.models, atelier._qwen_cache)
        verified: list[dict[str, str]] = []
        seen = set(hist)
        used_cats: set[str] = set()
        for item in generated:
            txt = item["text"]
            if txt in seen:
                continue
            real_cat = _verify_edit_bubble(txt, state, atelier)
            if real_cat is not None:
                verified.append({"category": real_cat, "text": txt})
                seen.add(txt)
                used_cats.add(real_cat)
        for fallback in curated_edit:
            if len(verified) >= 5:
                break
            if fallback["text"] not in seen and (fallback["category"] not in used_cats or len(verified) < 4):
                verified.append(fallback)
                seen.add(fallback["text"])
                used_cats.add(fallback["category"])
        return {"mode": "edit", "source": adviser, "items": verified[:5]}
    except Exception:
        return {"mode": "edit", "source": "curated", "items": curated_edit}
