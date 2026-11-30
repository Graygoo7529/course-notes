"""固定中文假设，本地量化 ONNX 前向计算；没有网络调用。"""

from importlib import import_module
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import PROJECT, workbook_hash

MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
FILES = {
    "onnx/model_quantized.onnx": "27c39e884c14b03cf46cfc5485971b6db70ff330220d93dfe729c63fde43af0e",
    "tokenizer.json": "3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810",
    "config.json": "4e4430c95100d613df80fa01276f231931e1b535557cf62fbb3cc50323e50cca",
}
HYPOTHESES = {
    "直接讨论": "这段正文在讨论农夫山泉与娃哈哈的舆论争议，或人们针对这场争议的反应。",
    "事件背景": "这段正文在介绍或纪念与这场事件有关的人物或企业，但没有讨论双方的争议。",
    "无关": "这段正文有其他明确的主题，例如普通商品介绍、体育比赛或日常生活，与这场品牌争议无关。",
}
MIN_ENTAILMENT = 0.50
MIN_MARGIN = 0.10


def choose(scores: np.ndarray) -> str:
    runner_up, best = np.argsort(scores)[-2:]
    if scores[best] < MIN_ENTAILMENT or scores[best] - scores[runner_up] < MIN_MARGIN:
        return "信息不足"
    return tuple(HYPOTHESES)[best]


def predict_local(run: Path, cases: pd.DataFrame) -> None:
    try:
        ort = import_module("onnxruntime")
        tokenizer_class = import_module("tokenizers").Tokenizer
    except ImportError as exc:
        raise ValueError("本地 NLI 需要可选依赖，请用 uv run --group nli 运行") from exc

    folder = PROJECT / "models/mdeberta-v3-base-mnli-xnli"
    out = run / "sealed/nli.parquet"
    if out.exists():
        raise ValueError("已有冻结预测，不覆盖；请使用新的运行目录")
    for name, expected in FILES.items():
        if workbook_hash(folder / name) != expected:
            raise ValueError(f"模型文件校验不符：{name}")
    config = json.loads((folder / "config.json").read_text("utf-8"))
    entail = config["label2id"]["entailment"]
    tokenizer = tokenizer_class.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512, strategy="only_first")
    tokenizer.enable_padding(pad_id=config["pad_token_id"], pad_token="[PAD]")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(folder / "onnx/model_quantized.onnx"), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    results = []
    for case, body in zip(cases["id"], cases["body"]):
        # 同一正文与三个假设一批；截断正文，不截掉用于判别的假设。
        encoded = tokenizer.encode_batch([(body, h) for h in HYPOTHESES.values()])
        tensors = {"input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64),
                   "attention_mask": np.asarray([e.attention_mask for e in encoded], dtype=np.int64)}
        logits = np.asarray(session.run(["logits"], tensors)[0])
        if logits.shape != (3, 3) or not np.isfinite(logits).all():
            raise ValueError("NLI 输出维度或数值异常")
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        scores = (probs / probs.sum(axis=1, keepdims=True))[:, entail]
        results.append((case, choose(scores), *scores.tolist(), any(e.overflowing for e in encoded)))
    predictions = pd.DataFrame.from_records(results, columns=[
        "id", "nli", "entail_direct", "entail_background", "entail_unrelated", "truncated"])
    predictions.to_parquet(out, index=False)
    report = {"model": MODEL, "revision": REVISION, "files_sha256": FILES, "hypotheses": HYPOTHESES,
              "min_entailment": MIN_ENTAILMENT, "min_margin": MIN_MARGIN, "provider": session.get_providers(),
              "onnxruntime": version("onnxruntime"), "tokenizers": version("tokenizers"),
              "cases_sha256": workbook_hash(run / "sealed/cases.parquet"), "predictions_sha256": workbook_hash(out),
              "cases": len(results), "truncated_cases": int(predictions["truncated"].sum())}
    (out.parent / "nli_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
