"""安全读取本地 .env 中的指定凭据，绝不打印或外泄密钥内容。"""

from __future__ import annotations

from pathlib import Path

from .config import PROJECT_ROOT

REQUIRED_KEYS = ("GLM_EMBEDDING", "TYPESAFE_API_KEY")


def _parse_env(env_path: Path) -> dict[str, list[str]]:
    if not env_path.is_file():
        raise ValueError("项目根目录缺少 .env；请复制 .env.example 为 .env 并在本地填写密钥")
    parsed: dict[str, list[str]] = {}
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        field, sep, raw_val = stripped.partition("=")
        if not sep:
            continue
        name = field.strip()
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        parsed.setdefault(name, []).append(val)
    return parsed


def is_valid_token(token: str) -> bool:
    """验证密钥为非空、无空白字符的可打印 ASCII 字符串。"""
    return bool(token) and token.isascii() and token.isprintable() and not any(c.isspace() for c in token)


def load_credential(name: str, env_path: Path = PROJECT_ROOT / ".env") -> str:
    """读取并校验单个密钥。"""
    entries = _parse_env(env_path).get(name, [])
    token = entries[0] if len(entries) == 1 else ""
    if not is_valid_token(token):
        raise ValueError(f"请在本地 .env 中提供唯一、格式合法的非空密钥：{name}")
    return token


def check_credentials_status(env_path: Path = PROJECT_ROOT / ".env") -> dict[str, bool]:
    """返回必需密钥的就绪布尔状态，不暴露任何密钥字符。"""
    if not env_path.is_file():
        return {k: False for k in REQUIRED_KEYS}
    entries = _parse_env(env_path)
    return {
        k: (len(entries.get(k, [])) == 1 and is_valid_token(entries[k][0]))
        for k in REQUIRED_KEYS
    }
