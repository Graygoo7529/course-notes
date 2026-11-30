"""只从本机 .env 取一个指定凭据，不打印文件或请求头。"""

from pathlib import Path


def credential(path: Path, name: str = "TYPESAFE_API_KEY") -> str:
    if not path.is_file():
        raise ValueError("项目 .env 不存在；请在本机复制 .env.example 为 .env 并填写密钥")
    keys = []
    for line in path.read_text("utf-8-sig").splitlines():
        field, sep, value = line.strip().partition("=")
        if sep and field.strip() == name:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            keys.append(value)
    key = keys[0] if len(keys) == 1 else ""
    if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ValueError(f"请在本机项目 .env 中填写唯一的非空 {name}")
    return key
