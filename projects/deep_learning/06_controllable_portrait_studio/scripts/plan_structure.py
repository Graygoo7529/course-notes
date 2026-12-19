"""本地中文分问对照：冻结小语言模型，各自判断长度与弯曲，不把真值或文件名放进提示。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from portrait_studio.validation import checked
if __package__:
    from .structure_text import GROUPS, SEEN, STUDY
    from .train_structure import fit_readout, goals, readout
else:
    from structure_text import GROUPS, SEEN, STUDY
    from train_structure import fit_readout, goals, readout


QWEN = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
FILES = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
}
QUESTIONS = (
    "最终要让发尾到哪里？A. 嘴唇、嘴角的高度 B. 下巴、下颌的高度 C. 未说明或不确定",
    "最终要哪种弯曲？A. 平直无卷 B. 微卷、小幅起伏 C. 明显波浪、大卷 D. 上直下卷，耳下才卷 E. 未说明或不确定",
)
EXAMPLES = (
    ("齐唇直发", "A", "A"), ("齐下巴的微卷发", "B", "B"),
    ("两边到嘴边，不要直发，要大卷", "A", "C"), ("两侧头发留到下巴，耳下开始明显波浪", "B", "D"),
    ("两边到下巴，不要卷发", "B", "A"), ("发型随你", "C", "E"),
)
CHALLENGE = [
    "把大卷收掉，头发笔直地落在下颌旁", "我改主意了，齐下颏的直发换成微微带弯的",
    "发尾碰着下巴，从上头就要有大幅度的起伏", "耳垂之前顺直，往下再烫卷，长度到下颌",
    "发尾对着嘴角，别烫，顺顺垂下", "不留到下颌了，唇边收尾，只有一点点弧度",
    "我想要卷得很明显的那款，最下面与嘴唇平齐",
]


def contrasts() -> list[tuple[str, int]]:
    """保持一个因素不动，另一因素给出正反要求。仅造训练对，不参与推理时的文本匹配。"""
    result = [(row[i], i) for row in GROUPS["train"] for i in SEEN]
    for length, short in (("下巴", False), ("唇线", True), ("下颌", False), ("嘴边", True)):
        other = "下巴" if short else "唇线"
        options = {4: "直发", 6: "大卷"} if short else {0: "直发", 1: "微卷", 2: "大卷", 3: "上直下卷"}
        for key, style in options.items():
            for bad in options.values():
                if bad != style:
                    result.extend([(f"发型要{style}，别做成{bad}，留到{length}", key),
                                   (f"到{length}的头发，放弃{bad}，换成{style}", key),
                                   (f"头发到{length}，不喜欢{bad}，我想要{style}", key)])
            result.extend([(f"长度别到{other}，改到{length}，{style}", key),
                           (f"画成{style}，留到{length}而不是{other}", key)])
    return result


def local_model(root: Path, device: str):
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    folder = root/QWEN.split("/")[1]
    for file, digest in FILES.items():
        checked(folder, file, digest)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, padding_side="left")
    if tok is None:
        raise ValueError("缺少 Qwen 分词器")
    model = Qwen3ForCausalLM.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                            dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    return tok, model


@torch.inference_mode()
def representations(root: Path, texts: list[str], device: str) -> torch.Tensor:
    tok, model = local_model(root, device)
    parts = []
    for i in range(0, len(texts), 16):
        prompts = [f"这是一个发型要求：{text}。总结最终需要的头发长度和卷度：" for text in texts[i:i+16]]
        batch = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        hidden = model.model(**batch, use_cache=False).last_hidden_state[:, -1]
        parts.append(torch.nn.functional.normalize(hidden.float()).cpu())
    return torch.cat(parts)


def probe(root: Path, out: Path, device: str, texts: list[str]) -> None:
    train = contrasts()
    eval_texts = texts + CHALLENGE
    if set(t for t, _ in train) & set(eval_texts[len(STUDY):]):
        raise ValueError("训练句进入了改写、否定或追加挑战组")
    x = representations(root, [t for t, _ in train]+eval_texts, device)
    y = torch.tensor(goals())
    report: dict = dict(model=QWEN, revision=REVISION, prompts=eval_texts, runs={})
    for name, n in (("original", len(GROUPS["train"])*len(SEEN)), ("contrast", len(train))):
        labels = [i for _, i in train[:n]]
        params = fit_readout(x[:n], y[labels])
        path = out/f"{name}.pt"
        torch.save(params, path)
        v = readout(params, x[len(train):])
        nearest = torch.cdist(v, y).argmin(1).view(-1, len(y))
        counts = (nearest == torch.arange(len(y))).sum(1).tolist()
        report["runs"][name] = dict(train=n, factors=v.tolist(), nearest=nearest.tolist(), counts=counts,
                                    sha256=sha256(path.read_bytes()).hexdigest())
        print(name, n, counts, nearest.tolist())
    (out/"probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")


def controls(length: str, curl: str) -> tuple[float, float, float] | None:
    if length not in ("A", "B") or curl not in ("A", "B", "C", "D") or (length, curl) == ("A", "D"):
        return None
    return float(length == "B"), {"A": 0., "B": 0.5, "C": 1., "D": 1.}[curl], float(curl == "D")


@torch.inference_mode()
def ask(root: Path, texts: list[str], device: str, *, examples: bool) -> list[dict]:
    tok, model = local_model(root, device)
    answers: list[list[str]] = []
    for j, (question, keys) in enumerate(zip(QUESTIONS, ("ABC", "ABCDE"), strict=True)):
        sequences = []
        for text in texts:
            instruction = f"用户的发型要求：「{text}」。排除被否定的内容，只判断用户想要的最终效果。{question}。只回答一个选项字母。"
            if examples:
                demo = "\n".join(f"要求：{item[0]}。答案：{item[j+1]}" for item in EXAMPLES)
                instruction = f"从要求中提取用户最终想画的发型，注意区分要与不要。\n{question}\n{demo}\n要求：{text}。只输出选项字母。答案："
            sequences.append(tok.apply_chat_template([{"role": "user", "content": instruction}],
                                                     tokenize=False, enable_thinking=False, add_generation_prompt=True))
        choices: list[str] = []
        for i in range(0, len(texts), 16):
            batch = tok(sequences[i:i+16], padding=True, add_special_tokens=False, return_tensors="pt").to(device)
            logits = model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1]
            selected = logits[:, tok.convert_tokens_to_ids(list(keys))].argmax(-1)
            choices.extend(keys[k] for k in selected.tolist())
        answers.append(choices)
    return [dict(text=t, length=l, curl=c, factors=controls(l, c))
            for t, l, c in zip(texts, *answers, strict=True)]


def run(root: Path, out: Path, device: str, examples: bool, fit: bool) -> None:
    names = ["train", "fresh", "negation"]
    texts = [s for key in names for row in GROUPS[key][:1 if key == "train" else 2] for s in row]
    out.mkdir(parents=True, exist_ok=False)
    if fit:
        probe(root, out, device, texts)
        return
    results = ask(root, texts, device, examples=examples)
    labels = goals()
    for i, row in enumerate(results):
        goal = labels[i % len(labels)]
        row["correct"] = row["factors"] == goal
    report = dict(model=QWEN, revision=REVISION, questions=QUESTIONS, classes=list(STUDY),
                  examples=EXAMPLES if examples else [], answers=results)
    (out/"answers.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    for row in results:
        print(row["text"], row["factors"], row["correct"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--root", type=Path, default=Path("checkpoints"))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--examples", action="store_true")
    mode.add_argument("--fit", action="store_true", help="冻结语言模型，训练两个读出层并比较")
    run(**vars(cli.parse_args()))
