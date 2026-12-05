"""项目路径、常量契约、脱敏工具与确定性哈希。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parent.parent.parent
DEFAULT_WORKBOOK = REPO_ROOT / "references" / "农夫山泉 视频号样本.xlsx"
DEFAULT_SHEET = "Sheet1"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = OUTPUTS_DIR / "cache"

EXPECTED_COLUMNS = (
    "序号",
    "发表时间",
    "简介",
    "分享量",
    "点赞量",
    "帐号昵称",
    "视频时长(秒)",
)
RECORD_DEDUP_FIELDS = (
    "发表时间",
    "简介",
    "分享量",
    "点赞量",
    "帐号昵称",
    "视频时长(秒)",
)

SEED = 42
DISPLAY_CAP = 100_000

# 外发模型前遮蔽显式个人标识与链接，严格保留品牌实体、数量数字与否定词。
IDENTIFIER_PATTERN = re.compile(
    r"https?://[^\s，。；]+|www\.[^\s，。；]+|[\w.+-]+@[\w.-]+\.[a-z]{2,}|"
    r"[@＠][\w.·-]+|(?:联系微信|微信(?:号|id)?|qq(?:号)?|电话|手机号|联系方式|vx)\s*[:：=]?\s*[a-z0-9_+-]{5,}|"
    r"(?:apikey_|sk-|hf_)[a-z0-9_-]{16,}|(?<!\d)(?:\+?86[- ]?)?1[3-9]\d[- ]?\d{4}[- ]?\d{4}(?!\d)|"
    r"\d{7,}[xX]?",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    """计算本地文件的 SHA-256 十六进制摘要。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    """对可序列化结构计算规范化 JSON 的 SHA-256 摘要。"""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def mask_identifiers(text: str) -> str:
    """遮蔽文本中的显式联系方式、外链与账号提及，不改变核心语义与否定关系。"""
    return IDENTIFIER_PATTERN.sub("［隐去标识］", text)
