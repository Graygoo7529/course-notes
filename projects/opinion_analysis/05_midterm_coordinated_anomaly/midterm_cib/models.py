"""在线模型调用与内容寻址 SQLite 原子缓存基础设施（GLM embedding-3 与 Jev 决策模型）。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from .config import CACHE_DIR, PROJECT_ROOT, mask_identifiers, sha256_json
from .credentials import load_credential

GLM_HOST = "open.bigmodel.cn"
GLM_MODEL = "embedding-3"
GLM_DIM = 1024
GLM_PRICE_PER_MILLION_TOKENS = 0.5  # 人民币元 / 百万 tokens（目录参考价）

JEV_HOST = "jevmodel.org"
JEV_MODEL = "jev-1.13.0"

# 冻结协议 1：跨账号相似文案的同稿改写 vs 同事实独立表述 vs 方向反转四分类判别
PAIRWISE_SCRIPT_QUESTIONS: dict[str, dict[str, Any]] = {
    "relation": {
        "type": "choice",
        "instructions": (
            "比较给出的［文案甲］与［文案乙］，仅依据文本字面与结构，判断二者是否属于同源文稿的改写。"
            "重点核查主客体品牌与否定方向是否一致，以及是否复用了可定位的独特措辞、细节槽位组合或叙述顺序；"
            "仅谈论同一公开事件、通用口号或品牌名重合不足以判为同稿。不猜测作者身份与事实真伪。"
        ),
        "criteria": {
            "script_variant": "事实陈述、针对对象与方向一致，且明确复用了相同的句式骨架、独特措辞组合或叙述顺序，属同稿改写或扩写。",
            "independent_same_fact": "虽围绕同一公开事实、新闻动态或通用口号且方向不冲突，但各自独立组织语言，缺乏同源文稿话术复用特征。",
            "opposite_or_diff_fact": "陈述了不同的事实细节，或品牌主客体对调、否定词反转、立场方向相反（如将缺甲有乙改为缺乙有甲）。",
            "insufficient_info": "至少一方文本过短、指代缺失或含义模糊，不足以作出上述判断。",
        },
    }
}
PAIRWISE_CLAIM_QUESTIONS = PAIRWISE_SCRIPT_QUESTIONS

# 第二问只发给首问 opposite_or_diff_fact；另一个缓存键，不影响已有四分类。
REVERSAL_QUESTIONS: dict[str, dict[str, Any]] = {
    "reversal": {
        "type": "choice",
        "instructions": "逐项对照两篇文案的场景、对象、谓词及否定方向。两者是否在同一场景下做了方向相反的表述？只判断可定位的文字，不猜测动机。",
        "criteria": {
            "brand_or_stance_reversal": "场景和所述事情一致，但品牌角色、肯否或针对同一对象的立场明确反转。",
            "different_detail": "不同的是地点、人物、数量、事件细节或话题；没有足够文字支持同场景方向反转。",
        },
    }
}

# 每题内部三选一；三道题之间不互斥。「没看懂」不是第四种内容功能。
ECOLOGY_QUESTIONS: dict[str, dict[str, Any]] = {
    name: {
        "type": "choice",
        "instructions": f"仅依据给定简介，判断是否{function}。其他功能可以同时存在。不要推测视频画面或作者动机。",
        "criteria": {
            "present": f"文字明确{function}。",
            "absent": "简介内容足以理解，但没有显示这项功能。",
            "unclear": "只有泛标签、信息缺失、指代不清或含义模糊，无法判断。",
        },
    }
    for name, function in {
        "controversy": "讨论农夫山泉与娃哈哈风波中的具体争议、品牌对比或抵制行动",
        "mourning": "悼念宗庆后或叙述其生平经历（仅以去世作为时间背景不算）",
        "commerce": "招揽购买或导流交易，例如招呼读者领券、进入购物车下单",
    }.items()
}


def format_pair_state(text_a: str, text_b: str) -> str:
    """将两条待比对文本格式化为标准对称输入。"""
    clean_a = mask_identifiers(text_a.strip())
    clean_b = mask_identifiers(text_b.strip())
    return f"［文案甲］\n{clean_a}\n\n［文案乙］\n{clean_b}"


class GLMEmbeddingClient:
    """智谱 embedding-3 客户端，内置逐条内容寻址 SQLite WAL 缓存与并发批处理。"""

    def __init__(
        self,
        cache_path: Path = CACHE_DIR / "glm_embedding3.sqlite3",
        env_path: Path = PROJECT_ROOT / ".env",
        model: str = GLM_MODEL,
        dimensions: int = GLM_DIM,
    ) -> None:
        self.cache_path = cache_path
        self.env_path = env_path
        self.model = model
        self.dimensions = dimensions
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.cache_path)) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    item_hash TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    vector_blob BLOB NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS batch_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    items INTEGER NOT NULL,
                    tokens INTEGER NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )

    def _item_key(self, masked_text: str) -> str:
        return sha256_json([GLM_HOST, self.model, self.dimensions, masked_text])

    def _load_cached(self, keys: list[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        if not keys:
            return found
        with closing(sqlite3.connect(self.cache_path)) as conn:
            # SQLite 单次绑定参数上限通常为 999/32766，按 500 分块稳妥读取
            for offset in range(0, len(keys), 500):
                chunk = keys[offset : offset + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT item_hash, vector_blob FROM embeddings WHERE item_hash IN ({placeholders})",
                    chunk,
                ).fetchall()
                for item_hash, blob in rows:
                    vec = np.frombuffer(blob, dtype=np.float32).copy()
                    if vec.shape == (self.dimensions,) and np.isfinite(vec).all():
                        found[item_hash] = vec
        return found

    @staticmethod
    def _make_batches(items: list[tuple[str, str]], max_bytes: int = 3000, max_len: int = 64):
        batch: list[tuple[str, str]] = []
        used_bytes = 0
        for key, text in items:
            # 超长单条做安全字符截断保护（短视频文案极少超过 1000 字）
            safe_text = text[:1500] if len(text.encode("utf-8")) > max_bytes - 16 else text
            cost = len(safe_text.encode("utf-8")) + 8
            if batch and (used_bytes + cost > max_bytes or len(batch) >= max_len):
                yield batch
                batch, used_bytes = [], 0
            batch.append((key, safe_text))
            used_bytes += cost
        if batch:
            yield batch

    def _request_batch(self, texts: list[str], api_key: str) -> tuple[np.ndarray, int]:
        payload = json.dumps(
            {"model": self.model, "dimensions": self.dimensions, "input": texts},
            ensure_ascii=False,
        ).encode("utf-8")
        url = f"https://{GLM_HOST}/api/paas/v4/embeddings"
        for attempt in range(4):
            req = Request(
                url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": "midterm-cib/0.1",
                },
                method="POST",
            )
            try:
                with urlopen(req, timeout=45) as resp:
                    reply = json.loads(resp.read().decode("utf-8"))
                data = sorted(reply["data"], key=lambda x: x["index"])
                if reply.get("model") != self.model or [x["index"] for x in data] != list(range(len(texts))):
                    raise ValueError("GLM embedding-3 响应模型名或索引序列不匹配")
                mat = np.asarray([x["embedding"] for x in data], dtype=np.float32)
                if mat.shape != (len(texts), self.dimensions) or not np.isfinite(mat).all():
                    raise ValueError("GLM embedding-3 返回向量维度或数值非法")
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                if np.any(norms == 0):
                    raise ValueError("GLM embedding-3 返回零向量")
                mat = mat / norms
                tokens = int(reply.get("usage", {}).get("total_tokens", 0))
                return mat, tokens
            except HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                    raise ValueError(f"GLM embedding-3 请求失败（HTTP {exc.code}）") from exc
            except URLError as exc:
                if attempt == 3:
                    raise ValueError(f"GLM embedding-3 网络连接异常：{exc.reason}") from exc
            time.sleep(2 ** (attempt + 1))
        raise RuntimeError("GLM embedding-3 重试次数已耗尽")

    def encode(
        self,
        texts: list[str],
        allow_network: bool = True,
        max_workers: int = 6,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """对输入文本列表做标识遮蔽并返回单位化 float32 嵌入矩阵 (N, D) 及统计摘要。"""
        if not texts:
            return np.empty((0, self.dimensions), dtype=np.float32), {
                "total_inputs": 0,
                "unique_inputs": 0,
                "cache_hits": 0,
                "network_fetched": 0,
                "tokens_used": 0,
            }

        masked = [mask_identifiers(t.strip()) or "［空文本］" for t in texts]
        key_list = [self._item_key(m) for m in masked]
        unique_map: dict[str, str] = {}
        for k, m in zip(key_list, masked):
            if k not in unique_map:
                unique_map[k] = m

        unique_keys = list(unique_map.keys())
        cached = self._load_cached(unique_keys)
        missing = [(k, unique_map[k]) for k in unique_keys if k not in cached]

        if missing and not allow_network:
            raise RuntimeError(f"本地缓存缺少 {len(missing)} 条向量，且当前禁用了网络请求（allow_network=False）")

        tokens_used = 0
        if missing:
            api_key = load_credential("GLM_EMBEDDING", self.env_path)
            batches = list(self._make_batches(missing))

            def worker(batch_items: list[tuple[str, str]]) -> int:
                batch_keys = [k for k, _ in batch_items]
                batch_texts = [t for _, t in batch_items]
                vecs, tok = self._request_batch(batch_texts, api_key)
                now = datetime.now(timezone.utc).isoformat()
                rows = [
                    (k, self.model, self.dimensions, vecs[idx].astype(np.float32).tobytes(), now)
                    for idx, k in enumerate(batch_keys)
                ]
                with self._lock:
                    with closing(sqlite3.connect(self.cache_path)) as conn, conn:
                        conn.executemany(
                            "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?, ?)",
                            rows,
                        )
                        conn.execute(
                            "INSERT INTO batch_logs (items, tokens, created_utc) VALUES (?, ?, ?)",
                            (len(batch_keys), tok, now),
                        )
                    for idx, k in enumerate(batch_keys):
                        cached[k] = vecs[idx]
                return tok

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(worker, b) for b in batches]
                for fut in as_completed(futures):
                    tokens_used += fut.result()

        matrix = np.vstack([cached[k] for k in key_list]).astype(np.float32, copy=False)
        stats = {
            "model": self.model,
            "dimensions": self.dimensions,
            "total_inputs": len(texts),
            "unique_inputs": len(unique_keys),
            "cache_hits": len(unique_keys) - len(missing),
            "network_fetched": len(missing),
            "tokens_used": tokens_used,
            "estimated_cost_rmb": round(tokens_used * GLM_PRICE_PER_MILLION_TOKENS / 1_000_000, 6),
        }
        return matrix, stats


class JevClient:
    """TypeSafe Jev 概率决策客户端，支持结构化多选判别与内容寻址 SQLite 缓存。"""

    def __init__(
        self,
        cache_path: Path = CACHE_DIR / "jev_decisions.sqlite3",
        env_path: Path = PROJECT_ROOT / ".env",
        model: str = JEV_MODEL,
    ) -> None:
        self.cache_path = cache_path
        self.env_path = env_path
        self.model = model
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.cache_path)) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS decisions (
                    task_hash TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )

    def _task_key(self, masked_state: str, questions: dict[str, dict[str, Any]]) -> str:
        return sha256_json([JEV_HOST, self.model, questions, masked_state])

    def _request_one(
        self,
        masked_state: str,
        questions: dict[str, dict[str, Any]],
        api_key: str,
    ) -> dict[str, Any]:
        payload = json.dumps(
            {"model": self.model, "state": masked_state, "questions": questions},
            ensure_ascii=False,
        ).encode("utf-8")
        url = f"https://{JEV_HOST}/v1/systemone"
        for attempt in range(4):
            req = Request(
                url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": "midterm-cib/0.1",
                },
                method="POST",
            )
            try:
                with urlopen(req, timeout=45) as resp:
                    reply = json.loads(resp.read().decode("utf-8"))
                if reply.get("model") != self.model or "answers" not in reply:
                    raise ValueError("Jev 响应缺少预期 model 或 answers 字段")
                parsed_answers: dict[str, Any] = {}
                for q_name, q_spec in questions.items():
                    ans = reply["answers"].get(q_name, {})
                    valid_labels = set(q_spec["criteria"].keys())
                    probs = ans.get("probabilities", {})
                    if (
                        ans.get("type") != "choice"
                        or ans.get("choice") not in valid_labels
                        or set(probs.keys()) != valid_labels
                        or not all(0.0 <= float(p) <= 1.0 for p in probs.values())
                    ):
                        raise ValueError(f"Jev 问题 {q_name} 返回值不符合冻结协议")
                    parsed_answers[q_name] = {
                        "choice": ans["choice"],
                        "confidence": float(ans.get("confidence", max(probs.values()))),
                        "probabilities": {k: float(v) for k, v in probs.items()},
                    }
                return {
                    "model": self.model,
                    "answers": parsed_answers,
                    "usage": reply.get("usage", {}),
                }
            except HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                    raise ValueError(f"Jev 请求失败（HTTP {exc.code}）") from exc
            except URLError as exc:
                if attempt == 3:
                    raise ValueError(f"Jev 网络连接异常：{exc.reason}") from exc
            time.sleep(2 ** (attempt + 1))
        raise RuntimeError("Jev 重试次数已耗尽")

    def decide_many(
        self,
        states: list[str],
        questions: dict[str, dict[str, Any]],
        allow_network: bool = True,
        max_workers: int = 4,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """批量执行结构化概率决策，自动复用缓存并并发请求缺失项。"""
        if not states:
            return [], {"total_inputs": 0, "unique_inputs": 0, "cache_hits": 0, "network_fetched": 0}

        masked_states = [mask_identifiers(s.strip()) for s in states]
        keys = [self._task_key(m, questions) for m in masked_states]
        unique_map: dict[str, str] = {}
        for k, m in zip(keys, masked_states):
            if k not in unique_map:
                unique_map[k] = m

        unique_keys = list(unique_map.keys())
        cached: dict[str, dict[str, Any]] = {}
        with closing(sqlite3.connect(self.cache_path)) as conn:
            for offset in range(0, len(unique_keys), 500):
                chunk = unique_keys[offset : offset + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT task_hash, response_json FROM decisions WHERE task_hash IN ({placeholders})",
                    chunk,
                ).fetchall()
                for t_hash, r_json in rows:
                    cached[t_hash] = json.loads(r_json)

        missing = [(k, unique_map[k]) for k in unique_keys if k not in cached]
        if missing and not allow_network:
            raise RuntimeError(f"本地缓存缺少 {len(missing)} 条 Jev 判别结果，且当前禁用了网络请求")

        if missing:
            api_key = load_credential("TYPESAFE_API_KEY", self.env_path)

            def worker(item: tuple[str, str]) -> None:
                k, m_state = item
                res = self._request_one(m_state, questions, api_key)
                now = datetime.now(timezone.utc).isoformat()
                payload_str = json.dumps(res, ensure_ascii=False)
                with self._lock:
                    with closing(sqlite3.connect(self.cache_path)) as conn, conn:
                        conn.execute(
                            "INSERT OR REPLACE INTO decisions VALUES (?, ?, ?, ?)",
                            (k, self.model, payload_str, now),
                        )
                    cached[k] = res

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(worker, item) for item in missing]
                for fut in as_completed(futures):
                    fut.result()

        results = [cached[k] for k in keys]
        stats = {
            "model": self.model,
            "total_inputs": len(states),
            "unique_inputs": len(unique_keys),
            "cache_hits": len(unique_keys) - len(missing),
            "network_fetched": len(missing),
        }
        return results, stats
