"""自动对照按模型概率筛选；人工入口不参与，字面图保持冻结。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from midterm_cib.config import sha256_file, sha256_json
from midterm_cib.coordination import run, run_jev
from midterm_cib.models import JEV_MODEL, PAIRWISE_SCRIPT_QUESTIONS, REVERSAL_QUESTIONS
from midterm_cib.rewrites import classify, CONTROLS, format_pair_state, jev_stars, narrative


def answer(schema, key, chosen, prob):
    labels = schema[key]["criteria"]
    return {"answers": {key: {
        "choice": chosen, "confidence": .51,  # 与所选类别的概率故意不同
        "probabilities": {k: prob if k == chosen else (1-prob)/(len(labels)-1) for k in labels},
    }}}


class JevMergeTests(unittest.TestCase):
    def test_star_cutoffs_and_negative_sibling_veto(self):
        rows = []
        for a,b,kind,cos,p in [("a","b","script_variant",.995,.70), ("a","c","script_variant",.995,.9),
                              ("b","c","independent_same_fact",.97,.8), ("b","e","script_variant",.995,.99),
                              ("a","f","script_variant",.99,.699), ("a","d","script_variant",.95,.9)]:
            probs = answer(PAIRWISE_SCRIPT_QUESTIONS,"relation",kind,p)["answers"]["relation"]["probabilities"]
            rows.append(dict(a=a,b=b,pair_id=a+b,model_label=kind,reversal_label=None,cosine=cos,
                             **{"prob_"+k:v for k,v in probs.items()}))
        c = pd.DataFrame(rows).assign(prob_different_detail=np.nan,prob_brand_or_stance_reversal=np.nan)
        posts = pd.DataFrame({"body_id":list("aaaabcdef"),"pub_time":range(9)})
        self.assertEqual(jev_stars(posts,c,.99), {"b":"a"})
        self.assertEqual(jev_stars(posts,c,.95), {"b":"a","d":"a"})
        c.loc[2,"model_label"] = "opposite_or_diff_fact"
        with self.assertRaisesRegex(ValueError,"反转细分"):
            jev_stars(posts,c,.95)

    def test_two_questions_and_two_offline_graphs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"coordination"
            texts = ["synthetic"+x for x in "ABC"]
            data = pd.DataFrame({"body":[texts[i] for i in [0,0,1,1,2,2]],
                                 "pub_time":pd.to_datetime([0,30,3500,3570,4500,30000],unit="s"),
                                 "account_id":["X","Y","X","Y","Z","W"],"excel_row":range(2,8),
                                 "text_mode":"narrative","duration_s":19,"ambiguous_tag":False,
                                 "tag_seq":[[]]*6})
            src = root/"01_posts_clean.parquet"
            data.to_parquet(src,index=False)
            pd.DataFrame({"account_id":data.account_id.unique(),"if_percentile":np.nan}).to_parquet(
                root/"02_account_anomalies.parquet",index=False)
            run(root,out,root,3,None)
            original = sha256_file(out/"03_validated_edges.parquet")
            a,b,c = map(sha256_json,texts)
            path = out/"rewrite_recall.parquet"
            pd.DataFrame({"a":[a,b],"b":[b,c],"cosine":[.97,.995],"row_a":[2,4],"row_b":[5,6]}).to_parquet(
                path,index=False)
            (out/"rewrite_recall.json").write_text(json.dumps(dict(candidates=2,cosine=.95,
                source_sha256=sha256_file(src),recall_sha256=sha256_file(path))),encoding="utf8")
            outcomes = {format_pair_state(x,y):label for x,y,label in CONTROLS}
            outcomes.update({format_pair_state(texts[0],texts[1]):"script_variant",
                             format_pair_state(texts[1],texts[2]):"opposite_or_diff_fact"})
            second = []
            def fake(states, schema, **kwargs):
                if schema == REVERSAL_QUESTIONS:
                    second.extend(states)
                    return [answer(schema,"reversal","different_detail",.9) for _ in states], {}
                return [answer(schema,"relation",outcomes[s],.8) for s in states], {}
            with patch("midterm_cib.rewrites.JevClient") as client:
                client.return_value.decide_many.side_effect = fake
                client.return_value.model = JEV_MODEL
                classify(narrative(root),out,False,sha256_file(src))
            self.assertEqual(second,[format_pair_state(texts[1],texts[2])])
            ledger = pd.read_parquet(out/"03_rewrite_candidates.parquet")
            self.assertEqual(ledger.reversal_label.notna().tolist(),[False,True])
            result = run_jev(root,out,root,3)
            self.assertEqual(result.groupby("cosine").mapped.first().to_dict(),{.95:1,.99:0})
            self.assertEqual(sha256_file(out/"03_validated_edges.parquet"),original)
            for scope,expected in [("",1),("cosine_099",2)]:
                changed = pd.read_parquet(out/"jev_merged"/scope/"03_edge_comparison.parquet")
                self.assertEqual(changed.loc[changed.window_min.eq(60),"distinct_texts_jev"].iloc[0],expected)
            # 残缺账本不能用“无变化”替代未运行的模型结果。
            m = out/"rewrite_review.json"
            meta = json.loads(m.read_text("utf8"))
            meta["reversal_pending"] = 1
            m.write_text(json.dumps(meta),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"完整性"):
                run_jev(root,out,root,3)
