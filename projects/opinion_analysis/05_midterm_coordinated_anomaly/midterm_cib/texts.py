"""保守拆分简介；锚点用于检索和抽查，不是对账号或文案的定性。"""

from __future__ import annotations

import re
import unicodedata

from .config import sha256_json

TAG = re.compile(r"#(\w+)(?:\[话题\])?")
SPACE = re.compile(r"\s+")
ESCAPED_SPACE = re.compile(r"\\[nrt]")
INVISIBLE = str.maketrans("", "", "\u200b\u200c\u200d\ufeff")

# 标签可以提供实体语境，但不把通用品牌标签当主张。
ENTITY = re.compile(r"娃哈哈|农夫山泉|钟睒睒|宗庆后")
CONTROVERSY = re.compile(r"抵制|下架|包装争议|辱华|媚日|舆论风波|舆论风暴|网暴|商战")
PERSON = re.compile(r"宗庆后|宗老")
MOURNING = re.compile(r"悼念|哀悼|缅怀|追思|一路走好|送别|创业历程|创业故事|生平回顾")
DEATH = re.compile(r"逝世|去世")
COMMERCE = re.compile(r"小黄车|购物车下单|领券|点击.{0,3}购买|直播间.{0,4}下单|橱窗.{0,4}(?:购买|自取)|拍下立减")
AXES = ("controversy", "mourning", "commerce")


def normalize(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).translate(INVISIBLE).lower()
    return SPACE.sub(" ", ESCAPED_SPACE.sub(" ", value)).strip()


def describe(text: str) -> dict:
    """输入规范化全文。ID 由全文而非分类/标签排序决定，空全文也有占位 ID。"""
    tags = TAG.findall(text)
    body = SPACE.sub(" ", TAG.sub(" ", text)).strip()
    length = sum(c.isalnum() for c in body)
    mode = ("narrative" if length >= 10 else "short_slogan" if length else
            "tag_only" if tags else "empty")
    matches = (CONTROVERSY.search(text) if ENTITY.search(text) else None,
               MOURNING.search(text) if PERSON.search(text) else None, COMMERCE.search(text))
    return {
        "text_id": sha256_json(text), "full_text": text, "body": body, "tag_seq": tags,
        "body_chars": length, "text_mode": mode,
        "mentions_death": bool(PERSON.search(text) and DEATH.search(text)),
        **{f"anchor_{axis}": match.group() if match else ""
           for axis, match in zip(AXES, matches, strict=True)},
    }
