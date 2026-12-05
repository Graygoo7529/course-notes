"""基础设施模块的离线单元测试。"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from midterm_cib.config import mask_identifiers, sha256_json
from midterm_cib.credentials import check_credentials_status, load_credential
from midterm_cib.models import GLMEmbeddingClient, format_pair_state


class InfraTests(unittest.TestCase):
    def test_mask_identifiers_preserves_brands_numbers_and_negation(self) -> None:
        raw = "联系微信 abc_12345 或 @张三 https://example.com/a 货架上没有娃哈哈，有12瓶农夫山泉"
        masked = mask_identifiers(raw)
        self.assertNotIn("abc_12345", masked)
        self.assertNotIn("@张三", masked)
        self.assertNotIn("https://example.com", masked)
        self.assertIn("没有娃哈哈", masked)
        self.assertIn("12瓶农夫山泉", masked)

    def test_sha256_json_key_order_invariant(self) -> None:
        self.assertEqual(sha256_json({"a": 1, "b": 2}), sha256_json({"b": 2, "a": 1}))

    def test_credentials_validation_without_leaking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("GLM_EMBEDDING='valid_key_123'\nTYPESAFE_API_KEY=  \n", encoding="utf-8")
            status = check_credentials_status(env_file)
            self.assertTrue(status["GLM_EMBEDDING"])
            self.assertFalse(status["TYPESAFE_API_KEY"])
            self.assertEqual(load_credential("GLM_EMBEDDING", env_file), "valid_key_123")
            with self.assertRaises(ValueError):
                load_credential("TYPESAFE_API_KEY", env_file)

    def test_embedding_sqlite_offline_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "emb.sqlite3"
            client = GLMEmbeddingClient(cache_path=db_path, dimensions=4)
            key = client._item_key("测试文本")
            vec = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
            with closing(sqlite3.connect(db_path)) as conn, conn:
                conn.execute(
                    "INSERT INTO embeddings VALUES (?, ?, ?, ?, ?)",
                    (key, client.model, 4, vec.tobytes(), "2026-12-05T00:00:00Z"),
                )
            mat, stats = client.encode(["测试文本"], allow_network=False)
            self.assertEqual(mat.shape, (1, 4))
            self.assertEqual(stats["cache_hits"], 1)
            self.assertEqual(stats["network_fetched"], 0)
            np.testing.assert_allclose(mat[0], vec)

    def test_format_pair_state_masks_both_sides(self) -> None:
        formatted = format_pair_state("加手机号 13812345678 看超市", "访问 www.test.cn 了解详情")
        self.assertNotIn("13812345678", formatted)
        self.assertNotIn("www.test.cn", formatted)
        self.assertIn("［文案甲］", formatted)
        self.assertIn("［文案乙］", formatted)


if __name__ == "__main__":
    unittest.main()
