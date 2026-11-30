"""仅用账号自身的观测生成画像。图不参与特征构造或聚类。"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["posts", "active_days", "peak_hour_fraction", "median_gap_s", "gap_cv",
            "reuse_fraction", "median_body_chars", "median_duration_s"]
LOG_FEATURES = {"posts", "active_days", "median_gap_s", "median_body_chars", "median_duration_s"}


def features(records: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for account, group in records.groupby("account", sort=True):
        times = group["time"].sort_values()
        secs = times.to_numpy(dtype="datetime64[s]").astype(np.int64)
        gaps = np.diff(secs)
        counts = np.searchsorted(secs, secs + 3600, side="right") - np.arange(len(secs))
        comparable = group.loc[group["comparable"]]
        rows.append((account, len(comparable), len(group), times.dt.date.nunique(),
                     counts.max() / len(group), np.median(gaps) if gaps.size else np.nan,
                     gaps.std() / gaps.mean() if gaps.size and gaps.mean() > 0 else np.nan,
                     1 - comparable["body"].nunique() / len(comparable),
                     comparable["body_chars"].median(), group["duration"].median()))
    return pd.DataFrame.from_records(rows, columns=["account", "comparable_posts", *FEATURES])


def modeling_features(table: pd.DataFrame) -> pd.DataFrame:
    """KMeans 与 Isolation Forest 共用完全相同的特征筛选、变换和标准化。"""
    x = table[FEATURES].astype(float).copy()
    for col in FEATURES:
        if x[col].isna().mean() > 0.2 or x[col].nunique() <= 1:
            del x[col]
            continue
        low, high = x[col].quantile([0.01, 0.99])
        x[col] = x[col].clip(low, high).fillna(x[col].median())
        if col in LOG_FEATURES:
            x[col] = np.log1p(x[col])
    if x.empty:
        return x
    return pd.DataFrame(StandardScaler().fit_transform(x), columns=x.columns, index=x.index)


def cluster(table: pd.DataFrame, cfg: dict, out: Path) -> dict:
    if len(table) < cfg["min_cluster_accounts"]:
        return {"status": "insufficient_accounts", "accounts": len(table)}
    for col in FEATURES:
        table[f"missing_{col}"] = table[col].isna()
    z = modeling_features(table)
    if z.empty or len(z.drop_duplicates()) < 5:
        return {"status": "insufficient_feature_variation"}

    metrics = {}
    for k in (3, 4, 5):
        model = KMeans(n_clusters=k, n_init=20, random_state=cfg["seed"]).fit(z)
        labels = model.labels_
        table[f"k{k}"] = labels + 1
        metrics[k] = {"silhouette": round(float(silhouette_score(z, labels)), 3),
                      "sizes": np.bincount(labels).tolist()}
        if k == 4:
            table["distance_to_center"] = model.transform(z).min(axis=1)
    profiles = table.groupby("k4")[FEATURES].median()
    profiles.insert(0, "accounts", table["k4"].value_counts().reindex(profiles.index).to_numpy())
    profiles.to_csv(out / "cluster_medians.csv")
    table.sort_values(["k4", "distance_to_center", "account"]).groupby("k4").head(3).to_csv(
        out / "cluster_examples.csv", index=False)

    values = pd.DataFrame(z, index=table.index).groupby(table["k4"]).median()
    fig = Figure(figsize=(10, 4), layout="constrained")
    ax = fig.subplots()
    bound = max(1, np.abs(values.to_numpy()).max())
    im = ax.imshow(values.to_numpy(), cmap="PuOr", vmin=-bound, vmax=bound, aspect="auto")
    ax.set_xticks(range(len(z.columns)), z.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(profiles)), [f"K{i} (n={n})" for i, n in profiles["accounts"].items()])
    ax.set_title("Behavior profiles | median standardized feature | k=4")
    fig.colorbar(im, ax=ax, label="z")
    fig.savefig(out / "cluster_profiles.svg")
    return {"status": "fitted", "features": list(z.columns), "by_k": metrics}
