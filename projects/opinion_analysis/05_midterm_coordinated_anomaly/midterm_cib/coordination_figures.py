"""图 4 由已检验边和成员原行生成；时间先后不解释为转发路径。"""

from collections import defaultdict
from itertools import combinations
from math import ceil, sqrt
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd

from .config import SEED


def figures(edges: pd.DataFrame, log: pd.DataFrame, members: pd.DataFrame, accounts: pd.DataFrame, out: Path):
    sig = edges.loc[edges.significant].copy()
    sig["weight"] = -np.log10(sig.q_main)
    graph = nx.from_pandas_edgelist(sig,"u","v",["weight","distinct_texts"])
    comp = sorted(nx.connected_components(graph),key=lambda g:(-len(g),sorted(g)))
    groups, coords, node_info = {}, {}, []
    width = max(1,ceil(sqrt(len(comp))))
    for i,s in enumerate(comp):
        sub = graph.subgraph(s)
        communities = nx.community.louvain_communities(sub,seed=SEED,weight="weight") if len(s)>6 else [s]
        for c in sorted(communities,key=min):
            group_id = max(groups.values(),default=0)+1
            groups.update(dict.fromkeys(c,group_id))
        xy = nx.spring_layout(sub,seed=SEED,weight="weight",scale=.85)
        for a,pos in xy.items():
            coords[a] = pos + [2.15*(i % width),-2.15*(i//width)]
            node_info.append(dict(account_id=a,component=i+1,community=groups[a],size=len(s),
                                  degree=graph.degree[a],density=nx.density(sub),
                                  if_percentile=accounts.at[a,"if_percentile"]))
    pd.DataFrame.from_records(node_info, columns=["account_id","component","community","size","degree","density","if_percentile"]
                 ).to_csv(out/"03_nodes.csv",index=False)
    fig = Figure(figsize=(12,8),layout="constrained")
    ax = fig.subplots()
    scope = str(edges.scope.iloc[0]) if len(edges) else ""
    prefix = f"Jev model (cosine >= {scope.removeprefix('jev_cosine_')}) | " if scope.startswith("jev_cosine_") else ""
    ax.set_title(f"{prefix}60 min | BiCM q <= 0.01 | {len(graph)} accounts, {len(sig)} edges")
    ax.axis("off")
    for color,style,subset in [("#52657b","solid",sig[sig.rewrite_events.eq(0) & sig.distinct_texts.ge(2)]),
                               ("#b55920","solid",sig[sig.rewrite_events.gt(0) & sig.distinct_texts.ge(2)]),
                               ("#858585","dashed",sig[sig.distinct_texts.eq(1)])]:
        nx.draw_networkx_edges(graph,coords,edgelist=list(zip(subset.u,subset.v)),edge_color=color,style=style,ax=ax)
    def ring(a):
        p = accounts.at[a,"if_percentile"]
        return "#333333" if pd.isna(p) else "#db421a" if p>=95 else "#9ebfce"
    if graph:
        nx.draw_networkx_nodes(graph,coords,node_size=70,node_color=[f"C{groups[a]%10}" for a in graph],
                               edgecolors=[ring(a) for a in graph],linewidths=1.5,ax=ax)
    ax.legend(handles=[Line2D([],[],color=c,linestyle="--" if ls=="--" else "-",label=l) for c,ls,l in
                       [("#52657b","-","Cross-text"),("#858585","--","One text"),
                        ("#b55920","-","Rewrite-supported")]]+
              [Line2D([],[],marker="o",markeredgecolor=c,markerfacecolor="white",linestyle="",label=l)
               for c,l in [("#333333","Unscored"),("#db421a","IF >= P95"),("#9ebfce","Other scored")]],
              loc="upper center",bbox_to_anchor=(.5,0),ncol=3)
    fig.savefig(out/"coordination_topology.svg")

    # 在真实同场的三人组中，首先比较共同出现的文案数，再比较日期数；退化时展示一对。
    strong = set(zip(sig.loc[sig.distinct_texts.ge(2),"u"],sig.loc[sig.distinct_texts.ge(2),"v"]))
    context = members.loc[members.event_id.isin(log.event_id.unique()) & members.representative]
    triples = defaultdict(list)
    for eid,g in context.groupby("event_id"):
        for t in combinations(sorted(g.account_id),3):
            if all(pair in strong for pair in combinations(t,2)):
                triples[t].append((eid,g.family_id.iloc[0],g.pub_time.min().date()))
    eligible = [(len({v[1] for v in hits}),len({v[2] for v in hits}),len(hits),t)
                for t,hits in triples.items() if len({v[1] for v in hits})>=2]
    selected = ()
    if eligible:
        selected = max(eligible)[-1]
    elif len(sig):
        best = sig.sort_values(["distinct_texts","distinct_days","co_events","q_main"],
                               ascending=[False,False,False,True]).iloc[0]
        selected = (best.u,best.v)
    chosen = context[context.account_id.isin(selected)].copy()
    chosen = chosen[chosen.groupby("event_id").account_id.transform("size").eq(len(selected))]
    chosen["lag_s"] = (chosen.pub_time-chosen.groupby("event_id").pub_time.transform("min")).dt.total_seconds()
    chosen.sort_values(["pub_time","excel_row"]).to_csv(out/"03_lead_witness.csv",index=False)
    ordered = chosen.groupby("event_id").pub_time.min().sort_values()
    fig = Figure(figsize=(10,max(3.8,min(15,.38*len(ordered)+2))),layout="constrained")
    ax = fig.subplots()
    y = {eid:i for i,eid in enumerate(ordered.index)}
    for a,g in chosen.groupby("account_id"):
        ax.scatter(g.lag_s,g.event_id.map(y),label=a)
    ax.set_yticks(list(y.values()), [f"{dt:%m-%d %H:%M}  #{eid}" for eid,dt in ordered.items()])
    ax.set(title=prefix+"Across events: order of first observed post",xlabel="Seconds after first selected member",
           ylabel="Event (earliest selected member)")
    if selected:
        ax.legend()
    ax.invert_yaxis()
    fig.savefig(out/"coordination_lead_lag.svg")
