"""显式下载 E7 的固定公开资产。逐文件核对 SHA-256，不发送作品、问题或令牌。"""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from portrait_studio.validation import checked
if __package__:
    from .plan_structure import FILES, QWEN, REVISION
    from .structure_text import MODELS
else:
    from plan_structure import FILES, QWEN, REVISION
    from structure_text import MODELS


def fetch(root: Path, name: str) -> None:
    if name == "qwen":
        repo, revision, assets = QWEN, REVISION, FILES
    else:
        repo, revision, vocab, config, weights = MODELS[name]
        assets = {"vocab.txt": vocab, "config.json": config, "model.safetensors": weights}
    folder = root/repo.split("/")[1]
    folder.mkdir(parents=True, exist_ok=True)
    for filename, expected in assets.items():
        path = folder/filename
        if path.exists():
            checked(folder, filename, expected)
            continue
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
        with TemporaryDirectory(dir=folder) as tmp:
            temp = Path(tmp)/filename
            digest = sha256()
            with urlopen(url, timeout=120) as response, temp.open("xb") as output:
                while block := response.read(4*1024*1024):
                    digest.update(block)
                    output.write(block)
            if digest.hexdigest() != expected:
                raise ValueError(f"{name} / {filename} 校验失败")
            temp.rename(path)
    print(name, revision, "OK")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models", nargs="+", choices=[*MODELS, "qwen"])
    cli.add_argument("--root", type=Path, default=Path("checkpoints"))
    args = cli.parse_args()
    for name in args.models:
        fetch(args.root, name)
