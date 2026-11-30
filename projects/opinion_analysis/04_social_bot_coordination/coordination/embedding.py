"""全量建图正文的独立 Embedding-3 实验。默认离线预检，缓存齐则组装矩阵；--send 才联网。"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
import re
import time
from uuid import uuid4

import numpy as np
import pandas as pd

from .audit import PROJECT, workbook_hash
from .credentials import credential

BASE = PROJECT / "outputs/baseline/round1"
OUT = PROJECT / "outputs/embedding_experiment"
MODEL, DIM = "embedding-3", 1024
HOST = "open.bigmodel.cn"
# 不改变实体、立场和否定词；这些模式仅用于遮蔽明显标识，不保证自由文本完全匿名。
IDENTIFIERS = re.compile(
    r"https?://[^\s，。；]+|www\.[^\s，。；]+|[\w.+-]+@[\w.-]+\.[a-z]{2,}|"
    r"[@＠][\w.·-]+|(?:微信(?:号|id)|qq(?:号)?|电话|手机号|联系方式|vx)\s*[:：=]?\s*[a-z0-9_+-]{5,}|"
    r"(?:apikey_|sk-|hf_)[a-z0-9_-]{16,}|(?<!\d)(?:\+?86[- ]?)?1[3-9]\d[- ]?\d{4}[- ]?\d{4}(?!\d)|"
    r"\d{7,}[xX]?", re.I)


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def corpus() -> pd.DataFrame:
    # 仅这两列进入准备步骤；不加载表中作者、时间、原行或其他字段。
    rows = pd.read_parquet(BASE / "posts.parquet", columns=["template", "body"]).dropna()
    texts = rows.drop_duplicates().sort_values("template").reset_index(drop=True)
    if not texts["template"].is_unique or not texts["body"].is_unique or texts.empty:
        raise ValueError("精确模板与唯一正文不是一一对应")
    texts["input"] = texts["body"].map(lambda s: IDENTIFIERS.sub("［隐去标识］", s))
    return texts


def batches(texts):
    batch, size = [], 0
    for s in texts:
        # 保守地以 UTF-8 字节数作为上界，留出特殊 token 开销；不静默截断正文。
        cost = len(s.encode()) + 8
        if cost > 3050:
            raise ValueError("单篇超过本实验输入预算；未截断，须明确分段策略")
        if batch and (size + cost > 3050 or len(batch) == 64):
            yield batch
            batch, size = [], 0
        batch.append(s)
        size += cost
    if batch:
        yield batch


def decode(reply: dict, n: int) -> tuple[np.ndarray, int]:
    data = sorted(reply["data"], key=lambda x: x["index"])
    if reply["model"] != MODEL or [x["index"] for x in data] != list(range(n)):
        raise ValueError("模型或响应索引不一致")
    matrix = np.array([x["embedding"] for x in data], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1) if matrix.shape == (n, DIM) else np.array([])
    if len(norms) != n or not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("向量缺行、维度或数值异常")
    tokens = int(reply["usage"]["total_tokens"])
    if tokens < 0:
        raise ValueError("非法用量")
    return matrix, tokens


def fetch_batch(texts: list[str], key: str) -> tuple[np.ndarray, int]:
    payload = json.dumps({"model": MODEL, "dimensions": DIM, "input": texts}, ensure_ascii=False).encode()
    for attempt in range(4):
        conn = HTTPSConnection(HOST, timeout=45)
        try:
            conn.request("POST", "/api/paas/v4/embeddings", payload,
                         {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
            r = conn.getresponse()
            if r.status == 200:
                return decode(json.load(r), len(texts))
            if r.status not in (429, 500, 502, 503, 504) or attempt == 3:
                raise ValueError(f"Embedding-3 HTTP {r.status}；停止，不输出错误正文")
        finally:
            conn.close()
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError("重试已耗尽")


def run(send: bool, workers: int = 6) -> None:
    texts = corpus()
    unique = texts["input"].drop_duplicates().tolist()
    jobs = list(batches(unique))
    fingerprint = digest([MODEL, DIM, list(zip(texts["template"], texts["input"]))])
    folder = OUT / "cache"
    paths = [folder / (digest([HOST, MODEL, DIM, job]) + ".npz") for job in jobs]
    missing = [i for i, path in enumerate(paths) if not path.exists()]
    print(f"{len(texts)} 精确正文，{len(unique)} 唯一请求正文，{len(jobs)} 批；缺缓存 {len(missing)} 批", flush=True)
    if missing and not send:
        return
    if missing:
        folder.mkdir(parents=True, exist_ok=True)
        key = credential(PROJECT / ".env", "GLM_EMBEDDING")

        def cache(i):
            vectors, tokens = fetch_batch(jobs[i], key)
            tmp = folder / f"{uuid4().hex}.tmp.npz"
            np.savez(tmp, vectors=vectors, tokens=tokens)
            os.replace(tmp, paths[i])

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(cache, i) for i in missing]
            try:
                for n, f in enumerate(as_completed(futures), 1):
                    f.result()
                    if n % 50 == 0 or n == len(missing):
                        print(f"已缓存本次 {n}/{len(missing)} 批", flush=True)
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
    blocks, tokens = [], 0
    for path, job in zip(paths, jobs, strict=True):
        with np.load(path, allow_pickle=False) as b:
            block = b["vectors"]
            if block.shape != (len(job), DIM) or not np.isfinite(block).all():
                raise ValueError(f"损坏的批次缓存 {path.name}")
            blocks.append(block)
            tokens += int(b["tokens"])
    index = {s: i for i, s in enumerate(unique)}
    matrix = np.concatenate(blocks)[[index[s] for s in texts["input"]]]
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("缓存向量不能单位化")
    np.save(OUT / "vectors.npy", matrix / norm)
    texts.to_parquet(OUT / "corpus.parquet", index=False)
    summary = {"model": MODEL, "dimensions": DIM, "provider": HOST, "corpus_sha256": fingerprint,
               "source_sha256": json.loads((BASE / "manifest.json").read_text())["input_sha256"],
               "vectors_sha256": workbook_hash(OUT / "vectors.npy"),
               "templates": len(texts), "unique_inputs": len(unique), "batches": len(jobs),
               "masked_templates": int(texts["body"].ne(texts["input"]).sum()), "tokens": tokens,
               "estimated_yuan_at_list_price": tokens * 0.5 / 1_000_000,
               "assembled_utc": datetime.now(timezone.utc).isoformat()}
    (OUT / "embedding_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    print(f"向量已齐：{matrix.shape}；成功批次累计 {tokens} tokens", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true", help="许可发送全部建图唯一正文，跳过已有缓存")
    run(parser.parse_args().send)
