import unittest

import pandas as pd

from coordination.shortlist import burst_windows, candidate_tables, coordinated


class ShortlistTest(unittest.TestCase):
    def test_same_partner_distinct_families_dates_and_witnesses_are_all_required(self):
        ev = pd.DataFrame({"u": ["a"] * 4, "v": ["b", "b", "b", "c"],
                           "template": ["T1", "T2", "T3", "T4"], "event_date": [1, 1, 2, 2],
                           "row_u": [2, 3, 4, 4], "row_v": [12, 13, 14, 15]})
        self.assertEqual(coordinated(ev, ev, set())["v"].tolist(), ["b"] * 3)
        self.assertTrue(coordinated(ev, ev.assign(row_v=[12, 13, 99, 15]), set()).empty)
        self.assertTrue(coordinated(ev.assign(event_date=1), ev, set()).empty)
        self.assertTrue(coordinated(ev, ev, {frozenset(("T1", "T3"))}).empty)
        self.assertTrue(coordinated(ev.assign(template=["T1", "T2", "T2", "T3"]),
                                    ev.assign(template=["T1", "T2", "T2", "T3"]), set()).empty)

    def test_inclusive_hour_same_text_distinct_times_and_score_gate(self):
        t = pd.Timestamp("2024-03-01")
        seconds = [0, 1, 2, 3, 4, 5, 6, 7, 8, 3600, 3600]
        rows = pd.DataFrame({"account": ["a"] * 11, "body": ["正文"] * 11, "excel_row": range(2, 13),
                             "comparable": [True] * 11, "time": t + pd.to_timedelta(seconds, unit="s")})
        accounts = pd.DataFrame({"account": ["a"], "percentile": [90.]})
        self.assertEqual(burst_windows(rows, accounts)["excel_row"].tolist(), list(range(2, 12)))
        self.assertTrue(burst_windows(rows, accounts.assign(percentile=89.9)).empty)
        self.assertTrue(burst_windows(rows.assign(body=["正文"] * 9 + ["新文"] * 2), accounts).empty)
        self.assertTrue(burst_windows(rows.assign(time=t + pd.to_timedelta(seconds[:-2] + [3601, 3601],
                                                                          unit="s")), accounts).empty)

    def test_same_group_post_is_not_counted_once_per_neighbor(self):
        pairs = pd.DataFrame({"event": ["E", "E"], "template": ["T", "T"], "u": ["a", "a"],
                              "v": ["b", "c"], "time_u": pd.to_datetime(["2024-03-01"] * 2),
                              "time_v": pd.to_datetime(["2024-03-01"] * 2),
                              "row_u": [2, 2], "row_v": [3, 4]})
        bursts = pd.DataFrame.from_records([], columns=["account", "anchor_row", "time", "excel_row"])
        accounts = pd.DataFrame({"account": ["a"], "percentile": [81.]})
        candidates, schedule = candidate_tables(pairs, bursts, accounts)
        self.assertEqual(len(schedule), 3)
        a = candidates.set_index("账号代号").loc["a"]
        self.assertEqual((a["涉及文案数"], a["见证发布次数"], a["同组直接伙伴"]), (1, 1, "b、c"))
