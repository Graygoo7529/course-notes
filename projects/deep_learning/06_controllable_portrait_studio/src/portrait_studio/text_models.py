"""本机中文模型资产与只读加载，结构研究和整画规划共用。"""

from pathlib import Path

import numpy as np


QWEN = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
FILES = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
}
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


def local_model(root: Path, device: str):
    import torch
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    from .validation import checked

    folder = root/QWEN.split("/")[1]
    for file, digest in FILES.items():
        checked(folder, file, digest)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, padding_side="left")
    if tok is None:
        raise ValueError("缺少 Qwen 分词器")
    model = Qwen3ForCausalLM.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                            dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    return tok, model


def encode(root: Path, name: str, texts: list[str], device: str) -> np.ndarray:
    import torch
    from transformers import BertForSequenceClassification, BertModel, BertTokenizer
    from .validation import checked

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
