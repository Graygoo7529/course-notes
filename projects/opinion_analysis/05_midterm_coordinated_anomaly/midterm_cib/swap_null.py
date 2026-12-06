"""按事件起始日换边的条件对照；不把有限次置换用作主图的 BH 输入。"""

from collections import Counter
from itertools import combinations
import random

import numpy as np
import pandas as pd


def swap_check(events: pd.DataFrame, inc: pd.DataFrame, tested: pd.DataFrame, draws: int, seed: int):
    if draws < 1:
        raise ValueError("置换次数至少为 1")
    rng = random.Random(seed)
    targets = {(u,v):int(n) for u,v,n in tested[["u","v","co_events"]].itertuples(index=False,name=None)}
    hist = {k:np.zeros(draws, dtype=int) for k in targets}
    layers = []
    day_map = events.set_index("event_id").start.dt.date
    for day,g in inc.groupby(inc.event_id.map(day_map)):
        pairs = list(g[["event_id","account_id"]].itertuples(index=False,name=None))
        members = {e:set(h.account_id) for e,h in g.groupby("event_id")}
        sizes = {e:len(s) for e,s in members.items()}
        degrees = Counter(a for _,a in pairs)
        # 嵌套邻集没有可交换的 2x2 棋盘；这类层保持原状参与零分布。
        sets = sorted(members.values(), key=len)
        frozen = all(s <= t for s,t in zip(sets,sets[1:]))
        attempts = accepted = 0
        for j in range(-1,draws):
            if not frozen:
                for _ in range((10 if j==-1 else 2)*len(pairs)):
                    i,k = rng.randrange(len(pairs)),rng.randrange(len(pairs))
                    e,a = pairs[i]
                    f,b = pairs[k]
                    attempts += 1
                    if e==f or a in members[f] or b in members[e]:
                        continue
                    members[e].remove(a)
                    members[e].add(b)
                    members[f].remove(b)
                    members[f].add(a)
                    pairs[i],pairs[k] = (e,b),(f,a)
                    accepted += 1
            if j >= 0:
                for s in members.values():
                    for edge in combinations(sorted(s),2):
                        if edge in hist:
                            hist[edge][j] += 1
        if degrees != Counter(a for s in members.values() for a in s) or sizes != {e:len(s) for e,s in members.items()}:
            raise ArithmeticError("换边改变度数")
        layers.append(dict(day=str(day), frozen=frozen, attempts=attempts, accepted=accepted,
                           acceptance_rate=accepted/attempts if attempts else None))
    return {"draws":draws,"seed":seed,"burn_in_sweeps":10,"spacing_sweeps":2,"layers":layers,
            "frozen_days":sum(bool(x["frozen"]) for x in layers),
            "edges":[dict(u=u,v=v,observed=n,mean=float(hist[u,v].mean()),
                          null_counts={str(k):v for k,v in sorted(Counter(hist[u,v].tolist()).items())},
                          empirical_tail=(1+int(np.sum(hist[u,v]>=n)))/(draws+1))
                     for (u,v),n in targets.items()]}
