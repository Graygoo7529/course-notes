from __future__ import annotations

import sqlite3
import unittest
from contextlib import closing

import httpx

from ai_coding_control.corpus import DEBTS, Row, plain_text, summary, term_rates, thread
from ai_coding_control.hn import Stratum, collect, load_sample
from ai_coding_control.review import EXAMPLES, draw, render


def story() -> Row:
    return dict(id=1, type="story", title="Coding", time=1735689600, descendants=4, kids=[2])


def comment(cid: int, parent: int, by: str, kids: list[int], **fields: object) -> Row:
    return dict(id=cid, type="comment", parent=parent, by=by, text="OK",
                time=1735689600 + cid, kids=kids, **fields)


GROUP = Stratum("main", "2025H1", "agent", 11)


class CorpusTests(unittest.TestCase):
    def test_frozen_strata(self) -> None:
        sample = load_sample()
        main = [g for g in sample.values() if g.sample == "main"]
        self.assertEqual((len(sample), len(main), len(set(main))), (63, 60, 12))
        self.assertEqual(sum(g.candidates or 0 for g in set(main)), 267)
        self.assertTrue(all(main.count(g) == 5 for g in set(main)))

    def test_resume_and_hidden_node(self) -> None:
        raw = {1: story(), 2: comment(2, 1, "hidden", [3], dead=True), 3: comment(3, 2, "a", [])}
        calls = []

        def respond(request: httpx.Request) -> httpx.Response:
            calls.append(request.url)
            if "search_by_date" in request.url.path:
                return httpx.Response(200, json={"nbPages": 1, "hits": []})
            if request.url.host == "hn.algolia.com":
                return httpx.Response(200, json={"id": 1, "children": []})
            return httpx.Response(200, json=raw[int(request.url.path.split("/")[-1].split(".")[0])])

        with closing(sqlite3.connect(":memory:")) as db, httpx.Client(transport=httpx.MockTransport(respond)) as c:
            collect(db, c, {1}, 1)
            collect(db, c, {1}, 1)
            self.assertEqual(len(calls), 5)
            (body,) = db.execute("SELECT body FROM cache WHERE id=2").fetchone()
            self.assertNotIn("hidden", body)
            self.assertNotIn("text", body)

    def test_missing_parent_does_not_rewire_or_remove_reply_subtree(self) -> None:
        items = {1: story(), 2: comment(2, 1, "a", [3]), 3: comment(3, 2, "b", [4], deleted=True),
                 4: comment(4, 3, "c", [5]), 5: comment(5, 4, "a", [])}
        s, cs, rs, diff = thread(1, GROUP, items, {2, 8}, {}, {2, 4})
        self.assertEqual((s["top"], s["orphan"], s["pairs"], s["paths"]), (1, 1, 1, 0))
        self.assertEqual((s["recovered"], s["pilot_only"]), (2, 1))
        self.assertEqual([(r["a1"], r["b"]) for r in rs], [(4, 5)])
        self.assertEqual({r["comment_id"] for r in cs}, {2, 4, 5})
        self.assertIn("index_only", {r["status"] for r in diff})

    def test_return_uses_earliest_direct_answer_only(self) -> None:
        items = {1: story(), 2: comment(2, 1, "a", [3, 6]), 3: comment(3, 2, "b", [5, 4]),
                 4: comment(4, 3, "a", []), 5: comment(5, 3, "a", []), 6: comment(6, 2, "a", [])}
        s, cs, rs, _ = thread(1, GROUP, items, set(), {}, set())
        self.assertEqual((s["self_reply"], s["pairs"], s["paths"], s["returns"]), (1, 3, 2, 1))
        self.assertEqual([(r["b"], r["a2"]) for r in rs if r["a2"]], [(3, 4)])
        self.assertEqual(summary([s], cs, rs)["openers"], 1)

    def test_rejects_wrong_parent(self) -> None:
        with self.assertRaisesRegex(ValueError, "parent"):
            thread(1, GROUP, {1: story(), 2: comment(2, 8, "a", [])}, set(), {}, set())

    def test_flat_hit_is_checked_against_official_parent(self) -> None:
        items = {1: story(), 2: comment(2, 1, "a", []), 3: comment(3, 2, "b", [])}
        s, _, rs, audit = thread(1, GROUP, items, {2}, {}, {2, 3})
        self.assertEqual((s["parent_only"], rs[0]["a1"], rs[0]["b"]), (1, 2, 3))
        self.assertTrue(audit[0]["parent_only"])

    def test_term_is_not_an_opinion(self) -> None:
        text = plain_text("&gt; Cognitive debt?<p>No. <i>Technical debt</i> in &lt;T&gt;.")
        self.assertEqual(text, "> Cognitive debt?\nNo. Technical debt in <T>.")
        self.assertEqual([k for k, v in DEBTS.items() if v.search(text)], ["technical", "cognitive"])
        self.assertFalse(DEBTS["cognitive"].search("cognitive load and code review"))

    def test_weight_threads_before_topics(self) -> None:
        # In topic A one tiny thread mentions a term and a large thread doesn't.
        stories = [
            dict(story_id=1, period="2025H1", topic="A", candidates=8, visible=1),
            dict(story_id=2, period="2025H1", topic="A", candidates=8, visible=99),
            dict(story_id=3, period="2025H1", topic="B", candidates=2, visible=100),
        ]
        rows = term_rates(stories, [dict(story_id=1, technical=False, cognitive=True, intent=False)])
        result = next(r for r in rows if r["term"] == "cognitive")
        self.assertEqual(result["fixed"], 0.25)
        self.assertEqual(result["mix"], 0.4)


class BlindTests(unittest.TestCase):
    def test_holdout_partition_and_masking(self) -> None:
        comments: dict[int, Row] = {}
        replies: list[Row] = []
        for group_index, group in enumerate(sorted(set(load_sample().values()), key=str)):
            # Up to eight dialogue triples plus ten independent parent/comment groups.
            for j in range(18):
                i = 1000 * (group_index + 1) + j * 3
                for cid in range(i, i + 3):
                    comments[cid] = dict(sample=group.sample, period=group.period, topic=group.topic,
                                         parent_id=cid - 1 if cid > i else 0, text=group.sample)
                replies.append(dict(sample=group.sample, period=group.period, topic=group.topic,
                                    a1=i, b=i+1, a2=i+2))
        dev, key, tasks = draw(comments, replies, 42)
        self.assertEqual((len(dev), len(tasks)), (30, 240))
        self.assertEqual((dev, key, tasks), draw(comments, replies, 42))
        opened = {i for r in dev for i in r["ids"]}
        held = {r[side] for r in key for side in ("left", "right") if r[side]}
        self.assertFalse(held & (opened | EXAMPLES))
        self.assertEqual({r["b"] for r in key if r["kind"] == "reply"},
                         {r["b"] for r in key if r["kind"] == "change"})
        for t in tasks:
            self.assertEqual(set(t), {"qid", "kind", "left", "right"})
            self.assertEqual(t["right"], "main")

    def test_forum_text_cannot_close_script(self) -> None:
        self.assertNotIn("</script><img", render([dict(right="</script><img src=x>")]))
