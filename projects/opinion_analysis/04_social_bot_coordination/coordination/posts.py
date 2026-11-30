"""工作簿行 → 保留原行号的记录、保守的相关性规则与两个分析子集。"""

import re
import unicodedata

import pandas as pd

from .audit import ACCOUNT, RECORD_FIELDS, TEXT, TIME

TAG = re.compile(r"#([\w·-]+)")
ENTITY = re.compile(r"农夫山泉|娃哈哈|哇哈哈|钟睒睒|宗庆后|宗馥莉")
CONTEXT = re.compile(
    r"支持|抵制|缅怀|悼念|离世|去世|逝世|争议|舆论|风波|回应|澄清|否认|"
    r"国籍|首富|第一桶金|销量|股价|下架|断货|捐款|爱国|网暴|抹黑|背刺|祭奠|追思|一路走好"
)
SHELF = re.compile(r"超市|货架|商场|便利店|门店")
PROMO = re.compile(r"整箱装|买一送一|优惠券|点击.{0,4}链接|购物车|下单立减|限时抢购")


def describe(text: str) -> tuple[str, str, str, int, str, str]:
    plain = unicodedata.normalize("NFKC", text).lower()
    # 工作簿中既有真正的换行，也有按字面保存的 \n、\t 和零宽空格。
    plain = re.sub(r"\\[nrt]", " ", plain).replace("\u200b", "").replace("\ufeff", "")
    normalized = " ".join(plain.split())
    # 长的连续 # 串可能把标签和叙述黏在一起；不猜边界，也不拿来连边。
    tags = TAG.findall(normalized)
    body = " ".join(TAG.sub(" ", normalized).replace("#", " ").replace("||", " ").split())
    length = sum(c.isalnum() for c in body)
    if any(len(tag) > 20 for tag in tags):
        label, reason = "unknown", "ambiguous_tag_boundary"
    elif not body or not length:
        label, reason = "unknown", "tag_only" if tags else "empty_or_symbols"
    elif ENTITY.search(body) and CONTEXT.search(body):
        label, reason = "related", "body_entity_and_context"
    elif "农夫山泉" in body and re.search("娃哈哈|哇哈哈", body) and SHELF.search(body):
        label, reason = "related", "two_brands_in_retail_context"
    elif PROMO.search(body) and not CONTEXT.search(body):
        if not ENTITY.search(body) and ENTITY.search(" ".join(tags)):
            label, reason = "unknown", "sales_with_event_tag_only"
        else:
            label, reason = "unrelated", "sales_without_event_context"
    else:
        label, reason = "unknown", "insufficient_body_evidence"
    return normalized, body, " ".join(tags), length, label, reason


def prepare(raw: pd.DataFrame, min_chars: int):
    # ID 由本工作簿昵称的首次出现次序决定；同名不拆分，改名不猜测。
    accounts = raw[ACCOUNT].mask(raw[ACCOUNT].astype(str).str.strip().eq(""))
    lookup = {name: f"U{i:05d}" for i, name in enumerate(accounts.dropna().unique(), 1)}
    ids = accounts.map(lookup)
    posts = raw.drop_duplicates(subset=list(RECORD_FIELDS)).copy()
    posts["excel_row"] = posts.index + 2
    posts["account"] = ids.loc[posts.index]
    posts["time"] = pd.to_datetime(posts[TIME], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    texts = posts[TEXT].astype(str)
    descriptions = {s: describe(s) for s in texts.unique()}
    columns = ["normalized", "body", "tags", "body_chars", "relevance", "reason"]
    details = pd.DataFrame.from_records([descriptions[s] for s in texts], columns=columns)
    posts = posts.reset_index(drop=True).join(details)
    posts["comparable"] = posts["body_chars"].ge(min_chars)
    posts["duration"] = pd.to_numeric(posts["视频时长(秒)"], errors="coerce")
    posts["duration"] = posts["duration"].where(posts["duration"].ge(0))
    return posts, ids


def select_accounts(related: pd.DataFrame, cfg: dict):
    counts = related.groupby("account")["comparable"].agg(["size", "sum"])

    def eligible(n, m):
        return counts.index[(counts["size"] >= n) & (counts["sum"] >= m)]

    strict = eligible(cfg["min_posts"], cfg["min_comparable"])
    relaxed = eligible(cfg["fallback_posts"], cfg["fallback_comparable"])
    fallback = len(strict) < cfg["min_cluster_accounts"]
    return (relaxed if fallback else strict), {
        "strict_accounts": len(strict), "fallback_accounts": len(relaxed),
        "applied": "fallback" if fallback else "strict",
    }
