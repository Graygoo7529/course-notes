"""固定起点窗口 → 二部参与表 → 带原行证据的精确正文候选图。"""

from itertools import combinations
from pathlib import Path

import networkx as nx
import pandas as pd
from matplotlib.figure import Figure


def build_graph(rows: pd.DataFrame, minutes: int, cfg: dict, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    events, members, evidence = [], [], []
    window = pd.Timedelta(minutes, unit="min")
    for template, group in rows.sort_values(["template", "time", "excel_row"]).groupby("template"):
        if group["account"].nunique() < 2:
            continue
        times = group["time"].array
        start = 0
        while start < len(group):
            end = int(times.searchsorted(times[start] + window, side="right"))
            batch = group.iloc[start:end]
            start = end
            # 第一条记录作为该账号的可回查时间代表；参与表仍保留所有原行。
            reps = batch.drop_duplicates("account").sort_values("account")
            n = len(reps)
            if n < 2:
                continue
            event = f"W{minutes}E{len(events) + 1:06d}"
            project = n <= cfg["max_projection_accounts"]
            events.append((event, template, batch["time"].iloc[0], batch["time"].iloc[-1],
                           n, len(batch), project))
            members.extend((event, row, user, t) for row, user, t in
                           batch[["excel_row", "account", "time"]].itertuples(index=False, name=None))
            if not project:
                continue
            endpoints = reps[["account", "excel_row", "time"]].itertuples(index=False, name=None)
            for (u, ru, tu), (v, rv, tv) in combinations(endpoints, 2):
                evidence.append((u, v, template, event, ru, rv, tu, tv,
                                 abs((tu - tv).total_seconds()), 1 / (n - 1)))

    event_df = pd.DataFrame.from_records(events, columns=[
        "event", "template", "start", "end", "accounts", "records", "projected"])
    member_df = pd.DataFrame.from_records(members, columns=["event", "excel_row", "account", "time"])
    ev = pd.DataFrame.from_records(evidence, columns=[
        "u", "v", "template", "event", "row_u", "row_v", "time_u", "time_v", "delta_s", "weight"])
    edges = ev.groupby(["u", "v"], as_index=False).agg(
        weight=("weight", "sum"), events=("event", "size"), templates=("template", "nunique"))
    edges["in_repeat_graph"] = edges["templates"] >= cfg["min_shared_templates"]
    repeated = edges.loc[edges["in_repeat_graph"]]
    witnesses = ev.merge(repeated[["u", "v"]], on=["u", "v"])
    if "exact_template" in rows:
        # 归并后两端可能是不同原文，不能用家族代表文本冒充双方原文。
        originals = rows.set_index("excel_row")
        review = witnesses.copy()
        for side in ("u", "v"):
            for col in ("body", "exact_template"):
                review[f"{col}_{side}"] = review[f"row_{side}"].map(originals[col])
        edge_unit = "reviewed families / unchanged exact texts"
    else:
        bodies = rows.drop_duplicates("template").set_index("template")["body"]
        review = witnesses.assign(body=witnesses["template"].map(bodies))
        edge_unit = "distinct exact texts (before variant review)"
    review.sort_values(["u", "v", "template", "time_u"]).to_json(
        out / "repeat_witnesses.jsonl", orient="records", lines=True, force_ascii=False,
        date_format="iso")
    graph = nx.Graph()
    graph.add_weighted_edges_from(repeated[["u", "v", "weight"]].itertuples(index=False, name=None))
    components = sorted(nx.connected_components(graph), key=lambda c: (-len(c), min(c)))
    if components:
        # 图仅展示一个分量；大分量不挤成无法阅读的整图。
        component = graph.subgraph(components[0])
        shown = sorted(component, key=lambda u: (-component.degree[u], u))[:20]
        local = component.subgraph(shown)
        pos = nx.spring_layout(local, weight="weight", seed=cfg["seed"])
        fig = Figure(figsize=(7, 5), layout="constrained")
        ax = fig.subplots()
        nx.draw_networkx(local, pos, ax=ax, node_color="#c7e5ef", node_size=1350,
                         font_size=9, width=[1 + local[u][v]["weight"] for u, v in local.edges])
        labels = {(u, v): n for u, v, n in repeated[["u", "v", "templates"]].itertuples(
            index=False, name=None) if local.has_edge(u, v)}
        nx.draw_networkx_edge_labels(local, pos, edge_labels=labels, ax=ax, font_size=8)
        ax.set_title(f"{minutes} min | {len(local)}/{len(component)} nodes in largest component\n"
                     f"edge label: {edge_unit}")
        ax.margins(0.2)
        ax.set_axis_off()
        fig.savefig(out / "largest_component.svg")
    # 二三元分量本身就是小群体，不把它们包装成算法发现。
    groups = []
    for component in components:
        if len(component) <= 3:
            groups.append(component)
        else:
            groups.extend(nx.community.louvain_communities(
                graph.subgraph(component), weight="weight", resolution=1, seed=cfg["seed"]))
    membership = pd.DataFrame.from_records(
        [(account, i) for i, group in enumerate(sorted(groups, key=lambda c: (-len(c), min(c))), 1)
         for account in sorted(group)], columns=["account", "community"])
    for name, df in [("events", event_df), ("event_members", member_df), ("edges", edges),
                     ("edge_evidence", ev), ("communities", membership)]:
        df.to_parquet(out / f"{name}.parquet", index=False)
    return {
        "joint_events": len(events), "event_member_records": len(member_df),
        "event_members_unique_accounts": member_df["account"].nunique(),
        "repeat_witness_records": len(set(witnesses["row_u"]) | set(witnesses["row_v"])),
        "oversize_events_not_projected": len(event_df) - int(event_df["projected"].sum()),
        "candidate_edges": len(edges), "repeat_edges": len(repeated),
        "repeat_nodes": len(graph), "component_sizes": [len(c) for c in components],
        "communities": len(groups),
    }, set(repeated[["u", "v"]].itertuples(index=False, name=None))
