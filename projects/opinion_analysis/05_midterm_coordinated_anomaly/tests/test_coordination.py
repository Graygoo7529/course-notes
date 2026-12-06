"""小图可穷举；同一批原行在字面图和归并图中分别只出现一次。"""

from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from midterm_cib.bicm import bh, evaluate, fit_degrees, right_tail
from midterm_cib.coevents import partition, project
from midterm_cib.coordination import run
from midterm_cib.config import sha256_file, sha256_json
from midterm_cib.rewrite_review import impact_flags
from midterm_cib.rewrites import approved_stars, recall
from midterm_cib.swap_null import swap_check


def fixture():
    # 3600 恰在边界，3601 另起事件。重复原行有一致秒数但不多计一次参与。
    data = [("a",0,"X",0),("a",0,"X",19),("a",3600,"Y",19),("a",3601,"X",0),
            ("b",86400,"X",5),("b",86400,"Y",0),("c",86300,"Z",6),("c",8000,"W",6)]
    p = pd.DataFrame.from_records(data,columns=["body_id","ts","account_id","duration_s"])
    return p.assign(excel_row=np.arange(2,2+len(p)),pub_time=pd.to_datetime(p.ts,unit="s"))


class CoordinationTests(unittest.TestCase):
    def test_closed_windows_members_ties_and_corroboration(self):
        ev,rows = partition(fixture(),60,{})
        self.assertEqual(rows.excel_row.nunique(),len(fixture()))
        g = rows[rows.event_id.eq(0)]
        self.assertEqual(g.excel_row.to_list(),[2,3,4])
        self.assertEqual(g.loc[g.representative,"excel_row"].to_list(),[2,4])
        edges,_,_ = project(ev,rows)
        x = edges.iloc[0]
        self.assertEqual((x.co_events,x.distinct_texts,x.distinct_days,x.ties,x.u_first,x.same_duration_events),
                         (2,2,2,1,1,1))
        self.assertEqual(x.net_lead_u,.5)

    def test_degree_fit_and_implicit_bh(self):
        rd,nc,p,err = fit_degrees(np.array([1,1,2]),np.array([2,1,1]))
        np.testing.assert_allclose(p@nc,rd,atol=1e-8,rtol=0)
        self.assertLess(err["max_col_error"],1e-8)
        # 完全饱和及孤立行不需要无穷大拉格朗日乘子。
        _,_,p,_ = fit_degrees(np.array([2,0]),np.array([1,1]))
        np.testing.assert_equal(p,[[0],[1]])
        np.testing.assert_allclose(bh(np.array([.002,.0001,.5]),100),[.1,.01,1])

    def test_absorbing_tail_matches_enumeration_and_tiny_right_tail(self):
        prob = np.array([.01,.17,.81])
        sizes = np.array([2,1,2])
        expanded = np.repeat(prob,sizes)
        for k in range(1,len(expanded)+1):
            ref = sum(np.prod(np.where(bits,expanded,1-expanded)) for bits in product([0,1],repeat=len(expanded))
                      if sum(bits)>=k)
            for grouped in [False,True]:
                self.assertAlmostEqual(right_tail(prob,sizes,k,grouped)/ref,1)
        for grouped in [False,True]:
            self.assertAlmostEqual(right_tail(np.array([1e-6]),np.array([8]),8,grouped)/1e-48,1)

    def test_full_activity_family_and_frozen_swap(self):
        ev,m = partition(fixture(),60,{})
        edges,_,_ = project(ev,m)
        inc = m[m.representative]
        _,_,full = evaluate(inc,edges,True)
        self.assertEqual(full["family"],6)
        common = inc[inc.event_id.isin(ev[ev.n_accounts.ge(2)].event_id)]
        report = swap_check(ev,common,edges,4,42)
        self.assertEqual(report["frozen_days"],2)
        self.assertEqual(report["edges"][0]["null_counts"],{"2":4})

    def test_temporal_recall_different_accounts_and_witness(self):
        p = pd.DataFrame({"body_id":["a","b","c","d"],"account_id":["X","Y","X","Z"],
                          "excel_row":[2,3,4,5],"pub_time":pd.to_datetime([3599,7199,3601,40000],unit="s")})
        r = recall(p,["a","b","c","d"],np.ones((4,1)),.99)
        self.assertEqual(set(zip(r.a,r.b)),{("a","b"),("b","c")})
        self.assertEqual(r.iloc[0][["row_a","row_b"]].tolist(),[2,3])

    def test_mandatory_review_and_no_transitive_merges(self):
        p = fixture()
        c = pd.DataFrame({"a":["a","b"],"b":["b","c"],"pair_id":["1","2"],"required_review":True})
        r = pd.DataFrame({"pair_id":["1","2"],"decision":"script_variant","note":"人工核对的具体复用处"})
        with self.assertRaises(ValueError):
            approved_stars(p,c,r.iloc[:1])
        mapping = approved_stars(p,c,r)
        self.assertEqual(mapping,{"b":"a"})
        ev,rows = partition(p,60,{})
        edges,_,_ = project(ev,rows)
        flags = impact_flags(p,c,pd.concat([edges.assign(window_min=60),edges.assign(window_min=30)]))
        self.assertTrue(flags[0])
        new, members = partition(p,60,mapping)
        re,_,_ = project(new,members)
        self.assertEqual(re.iloc[0].distinct_texts,1)
        self.assertEqual(re.iloc[0].co_events,2)
        self.assertEqual(set(members.excel_row),set(rows.excel_row))

    def test_offline_review_rebuild_leaves_literal_files_unchanged(self):
        # 仅合成测试使用已知标签；生产账本不包含这些判断。
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out = base/"network"
            data = fixture().assign(text_mode="narrative",body=lambda f:f.body_id+"合成测试的可读叙事正文",
                                    ambiguous_tag=False,tag_seq=[[]]*len(fixture()))
            data.to_parquet(base/"01_posts_clean.parquet",index=False)
            pd.DataFrame({"account_id":data.account_id.unique(),"if_percentile":np.nan}).to_parquet(
                base/"02_account_anomalies.parquet",index=False)
            run(base,out,base,3,None)
            original = sha256_file(out/"03_validated_edges.parquet")
            a,b = [sha256_json(k+"合成测试的可读叙事正文") for k in ("a","b")]
            cand = pd.DataFrame({"pair_id":["test"],"a":a,"b":b,"required_review":True,
                                 "audit_sample":True,"model_label":"script_variant"})
            path = out/"03_rewrite_candidates.parquet"
            cand.to_parquet(path,index=False)
            (out/"rewrite_review.json").write_text(json.dumps(dict(
                source_sha256=sha256_file(base/"01_posts_clean.parquet"),candidates_sha256=sha256_file(path),
                baseline_edges_sha256=original)),encoding="utf8")
            review = base/"synthetic.csv"
            pd.DataFrame({"pair_id":["test"],"decision":"script_variant","note":"合成夹具"}).to_csv(review,index=False)
            summary = run(base,out,base,3,review)
            self.assertEqual(summary["mapped"],1)
            self.assertEqual(sha256_file(out/"03_validated_edges.parquet"),original)
            delta = pd.read_parquet(out/"reviewed/03_edge_comparison.parquet")
            xy = delta[(delta.u=="X") & (delta.v=="Y") & (delta.window_min==60)].iloc[0]
            self.assertEqual((xy.distinct_texts_literal,xy.distinct_texts_reviewed),(2,1))
