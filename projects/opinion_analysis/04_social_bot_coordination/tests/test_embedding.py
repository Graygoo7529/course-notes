import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from coordination import embedding
from coordination.embedding_analysis import retrieve
from coordination.embedding_effect import apply_judgments, proof


class EmbeddingTest(unittest.TestCase):
    def test_batch_bounds_and_no_silent_truncation(self):
        texts = ["短"] * 100 + ["长" * 700] * 2
        batches = list(embedding.batches(texts))
        self.assertEqual([s for b in batches for s in b], texts)
        self.assertTrue(all(len(b) <= 64 and sum(len(s.encode()) + 8 for s in b) <= 3050 for b in batches))
        with self.assertRaises(ValueError):
            list(embedding.batches(["长" * 1100]))

    def test_response_is_indexed_complete_finite_and_nonzero(self):
        a, b = np.eye(2, embedding.DIM).tolist()
        reply = {"model": embedding.MODEL, "data": [{"index": 1, "embedding": b}, {"index": 0, "embedding": a}],
                 "usage": {"total_tokens": 7}}
        x, tokens = embedding.decode(reply, 2)
        self.assertEqual((tokens, x[0, 0], x[1, 1]), (7, 1, 1))
        for data in ([reply["data"][0]] * 2, [{"index": 0, "embedding": a}],
                     [{"index": 0, "embedding": [0.] * embedding.DIM}, reply["data"][0]],
                     [{"index": 0, "embedding": [float("nan")] * embedding.DIM}, reply["data"][0]]):
            with self.assertRaises(ValueError):
                embedding.decode({**reply, "data": data}, 2)

    def test_only_masked_unique_bodies_go_out_and_resume_is_offline(self):
        with TemporaryDirectory() as tmp:
            base, out = Path(tmp) / "base", Path(tmp) / "out"
            base.mkdir()
            pd.DataFrame({"body": ["报告 @abc", "报告 @xyz", "反驳", "不在建图范围"],
                          "account": ["private"] * 4, "template": ["T1", "T2", "T3", None]}).to_parquet(
                base / "posts.parquet", index=False)
            (base / "manifest.json").write_text(json.dumps({"input_sha256": "test"}))
            with (patch.object(embedding, "BASE", base), patch.object(embedding, "OUT", out),
                  patch.object(embedding, "credential", return_value="test-only") as cred,
                  patch.object(embedding, "fetch_batch", return_value=(np.eye(2, embedding.DIM), 13)) as call):
                embedding.run(False)
                cred.assert_not_called()
                call.assert_not_called()
                embedding.run(True)
                call.assert_called_once_with(["报告 ［隐去标识］", "反驳"], "test-only")
                result = np.load(out / "vectors.npy")
                np.testing.assert_array_equal(result[0], result[1])
                self.assertFalse(np.array_equal(result[0], result[2]))
                embedding.run(False)
                cred.assert_called_once()
                call.assert_called_once()
                self.assertEqual(json.loads((out / "embedding_manifest.json").read_text())["tokens"], 13)

    def test_ranks_exclude_self_and_use_id_order_for_ties(self):
        m = np.array([[1., 0.], [1., 0.], [1., 0.], [0., 1.]], dtype=np.float32)
        for matrix in (m, csr_matrix(m)):
            n, r = retrieve(matrix, list("ABCD"), [("A", "D")], k=2)
            self.assertEqual(n[n["query"].eq("B")]["neighbor"].tolist(), ["A", "C"])
            self.assertTrue(n["query"].ne(n["neighbor"]).all())
            self.assertEqual(r["rank"].tolist(), [3])

    def test_no_transitive_or_unreviewed_merge(self):
        ledger = pd.DataFrame.from_records([("B", "C", "merge", "A"), ("X", "Y", "uncertain", "")],
                                          columns=["a", "b", "decision", "representative"])
        self.assertEqual(apply_judgments({"A": "A", "B": "A"}, ledger), {"A": "A", "B": "A", "C": "A"})
        with self.assertRaises(ValueError):
            apply_judgments({"A": "A", "B": "A"}, ledger.assign(representative=["B", ""]))
        group = pd.DataFrame({"template": ["A", "C", "C"], "event_date": [1, 1, 2]})
        self.assertEqual(proof(group, set()), (False, False))
        self.assertEqual(proof(group, {frozenset(("A", "C"))}), (True, True))
