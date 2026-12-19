"""冻结中文编码器对照。句子编号只用于组装监督和评分，送给编码器的只有原文。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .evaluate_sidehair import STUDY
else:
    from evaluate_sidehair import STUDY


VOCAB = "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c"
MODELS = {
    "bge": ("BAAI/bge-small-zh-v1.5", "7999e1d3359715c523056ef9478215996d62a620", VOCAB,
            "3853a7979202c348751b753e36f579c41d8da7d36af617d3d907e1fc9b441f2a",
            "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"),
    "gte": ("thenlper/gte-small-zh", "af7bd46fbb00b3a6963c8dd7f1786ddfbfbe973a",
            "fc4b55153cc8633a75d9142e721f05e26c833b186b356b1b9251f3f789ed75e4",
            "a0ee9be96d6ef1cf5af255705b52590212ef834aa9547e17d93399c438b63fe4",
            "08045028316ab4071f5e2b2926acdb36a8c21ffc4fe709991e1171650ec61281"),
    "taiyi": ("IDEA-CCNL/Taiyi-CLIP-Roberta-102M-Chinese", "bc37cdc4554e7d30b11659221736cf9d7d35ee33", VOCAB,
              "ccc998bb63e85f4990dcc56c95ca9b4af1f7905ae8ec735e1cf24c0265d75ce5",
              "54e0f264020bfd6ce01d398e5604893785b33ed2e3580dd2c7ef36a743ec75bc"),
}
HELD = "short-soft"
# 每行同一套句式，第五到七列改变长度；训练只用六列，齐唇微卷整列留出。
TRAIN = [
    list(STUDY.values()),
    ["齐下巴的直发", "齐下巴的微卷发", "齐下巴的大波浪卷发", "齐下巴的头发，过耳垂才打卷",
     "齐唇直发", "齐唇微卷发", "齐唇大波浪卷发"],
    ["垂到下颌，拉直", "垂到下颌，稍微卷一点", "垂到下颌，卷得很明显", "垂到下颌，耳朵下方才卷，上面是直的",
     "垂到嘴唇，拉直", "垂到嘴唇，稍微卷一点", "垂到嘴唇，卷得很明显"],
    ["直的，发尾到下巴", "轻轻起伏，发尾到下巴", "整束波浪，发尾到下巴", "耳下才起伏，发尾到下巴",
     "直的，发尾到唇边", "轻轻起伏，发尾到唇边", "整束波浪，发尾到唇边"],
    ["两边到下巴，不要卷发", "两边到下巴，小幅度弯曲", "两边到下巴，不要直发，要大卷", "两边到下巴，耳垂以上别卷，下面卷",
     "两边到嘴边，不要卷发", "两边到嘴边，小幅度弯曲", "两边到嘴边，不要直发，要大卷"],
    ["给我下巴长度的顺直头发", "给我下巴长度的轻柔波浪", "给我下巴长度的明显卷发", "给我下巴长度的上直下卷发型，从耳下卷",
     "给我唇线长度的顺直头发", "给我唇线长度的轻柔波浪", "给我唇线长度的明显卷发"],
]
DEV = [
    ["直发到下颌", "微卷到下颌", "大波浪到下颌", "耳下卷发到下颌", "直发到嘴边", "微卷到嘴边", "大波浪到嘴边"],
    ["下巴那儿收尾，两旁笔直", "下巴那儿收尾，两旁微弯", "下巴那儿收尾，两旁起伏大", "下巴那儿收尾，过耳朵再弯",
     "唇线那儿收尾，两旁笔直", "唇线那儿收尾，两旁微弯", "唇线那儿收尾，两旁起伏大"],
]
FRESH = [
    ["像直尺一样垂到下巴尖", "下巴附近收住，略有弧度就好", "发丝一路翻着大浪落到下巴", "过了耳垂再打弯，发尾齐下巴",
     "像直尺一样垂到嘴角", "嘴角附近收住，略有弧度就好", "发丝一路翻着大浪落到嘴角"],
    ["把两侧熨平，长度对齐下颏", "头发及颏，带一点点自然卷", "头发及颏，做成起伏很大的卷儿", "下颏长的头发，只在耳垂往下烫卷",
     "把两侧熨平，长度对齐嘴角", "发梢齐嘴，带一点点自然卷", "发梢齐嘴，做成起伏很大的卷儿"],
]
NEGATIVE = [
    ["齐下巴，不要大波浪，只要直发", "齐下巴，不要大波浪，只要微卷", "齐下巴，不要直发，只要大波浪", "齐下巴，不要整头卷，耳下才卷",
     "齐唇，不要大波浪，只要直发", "齐唇，不要大波浪，只要微卷", "齐唇，不要直发，只要大波浪"],
    ["不要齐唇而要齐下巴的直发", "不要齐唇而要齐下巴的微卷", "不要齐唇而要齐下巴的大卷", "不要从头顶卷，过耳朵再卷到下巴",
     "不要齐下巴而要齐唇的直发", "不要齐下巴而要齐唇的微卷", "不要齐下巴而要齐唇的大卷"],
]
CHALLENGE = [
    "把大卷收掉，头发笔直地落在下颌旁", "我改主意了，齐下颏的直发换成微微带弯的",
    "发尾碰着下巴，从上头就要有大幅度的起伏", "耳垂之前顺直，往下再烫卷，长度到下颌",
    "发尾对着嘴角，别烫，顺顺垂下", "不留到下颌了，唇边收尾，只有一点点弧度",
    "我想要卷得很明显的那款，最下面与嘴唇平齐",
]
GROUPS = {"train": TRAIN, "dev": DEV, "fresh": FRESH, "negation": NEGATIVE}
SEEN = [i for i, name in enumerate(STUDY) if name != HELD]


def encode(root: Path, name: str, texts: list[str], device: str) -> np.ndarray:
    import torch
    from transformers import BertForSequenceClassification, BertModel, BertTokenizer
    from portrait_studio.validation import checked

    repo, _, vocab, config, weights = MODELS[name]
    folder = root/repo.split("/")[1]
    for filename, digest in (("config.json", config), ("model.safetensors", weights), ("vocab.txt", vocab)):
        checked(folder, filename, digest)
    tok = BertTokenizer(str(folder/"vocab.txt"))
    cls = BertForSequenceClassification if name == "taiyi" else BertModel
    net = cls.from_pretrained(folder, local_files_only=True, use_safetensors=True).eval().to(device)
    batch = tok(texts, padding=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = net(**batch)
    pooled = output.logits if name == "taiyi" else output.last_hidden_state[:, 0]
    if pooled.shape != (len(texts), 512) or not torch.isfinite(pooled).all():
        raise ValueError("文本编码异常")
    return torch.nn.functional.normalize(pooled.float()).cpu().numpy()


def run(root: Path, out: Path, device: str) -> None:
    out.mkdir(parents=True, exist_ok=False)
    texts = [t for group in GROUPS.values() for row in group for t in row]
    if len(texts) != len(set(texts)):
        raise ValueError("不同句组之间不能重复")
    report: dict = dict(prompts=GROUPS, classes=list(STUDY), held=HELD, models={})
    for name, model in MODELS.items():
        vectors = encode(root, name, texts, device).reshape(-1, len(STUDY), 512)
        data = dict(zip(GROUPS, np.split(vectors, np.cumsum(list(map(len, GROUPS.values())))[:-1]), strict=True))
        path = out/f"{name}.npz"
        np.savez(path, train=data["train"], dev=data["dev"], fresh=data["fresh"], negation=data["negation"])
        # 选编码器只看开发句的六类最近中心，不用图像验证人物或保留组合。
        means = data["train"][:, SEEN].mean(axis=0)
        centers = means/np.linalg.norm(means, axis=1, keepdims=True)
        hits = {k: int(((v[:, SEEN] @ centers.T).argmax(-1) == np.arange(len(SEEN))).sum())
                for k, v in data.items() if k != "train"}
        report["models"][name] = dict(source=model, hits=hits, sha256=sha256(path.read_bytes()).hexdigest())
        print(name, hits)
    (out/"text.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--root", type=Path, default=Path("checkpoints"))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    run(**vars(cli.parse_args()))
