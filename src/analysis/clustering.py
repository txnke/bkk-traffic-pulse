"""Unsupervised learning: group cameras by the *shape* of their daily traffic.

Each camera becomes a 48-dimensional vector: its average weekday and weekend
hourly traffic divided by its own mean (shape, not size). KMeans groups
similar shapes; k is chosen by the silhouette score instead of guessing.
Clusters are named automatically from their peak times so the names stay
honest when the data changes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


def profile_matrix(slots: pd.DataFrame, metric: str = "pcu",
                   dates: list[str] | None = None) -> pd.DataFrame:
    s = slots[slots["observed"]]
    if dates is not None:                 # e.g. training days only (no leakage)
        s = s[s["date"].isin(dates)]
    p = s.groupby(["camera_id", "is_weekend", "hour"])[metric].mean().unstack(["is_weekend", "hour"])
    p = p.T.groupby(level=0).transform(lambda x: x.fillna(x.mean())).T   # rare empty hours
    # light smoothing: 10-min noise should not decide the cluster
    p = p.T.groupby(level=0).transform(lambda x: x.rolling(3, center=True, min_periods=1).mean()).T
    p = p.div(p.mean(1), axis=0)          # shape, not volume
    p.columns = [f"{'we' if w else 'wd'}_{h:02d}" for w, h in p.columns]
    return p.fillna(1.0)


def _by_hour(center: pd.Series, prefix: str) -> pd.Series:
    part = center[[c for c in center.index if c.startswith(prefix)]]
    part.index = [int(c[-2:]) for c in part.index]
    return part


def name_cluster(center: pd.Series) -> str:
    """Name from the profile itself (hours 06-21, the collected window)."""
    wd, we = _by_hour(center, "wd_"), _by_hour(center, "we_")
    am, pm = wd.loc[6:9].mean(), wd.loc[16:19].mean()
    mid, late = wd.loc[11:14].mean(), wd.loc[20:21].mean()
    day = wd.loc[7:17]
    if day.max() / day.min() < 1.3 and pm < 1.25 * am:
        label = "All-day plateau"            # busy from 07 to 18 h without a clear rush hour
    elif mid >= max(am, pm):
        label = "Midday / commercial"
    elif am > 1.25 * pm:
        label = "Morning-peak (inbound)"
    elif pm > 1.25 * am:
        label = "Evening-peak (outbound)"
    else:
        label = "Two-peak commuter"
    if late > 0.95:
        label += ", busy late"
    if len(we) and we.loc[9:19].mean() < 0.8 * wd.loc[9:19].mean():
        label += ", quiet weekends"
    return label


def cluster_cameras(slots: pd.DataFrame, k_range=range(2, 8), random_state: int = 42,
                    dates: list[str] | None = None, k: int | None = None) -> dict:
    """k=None -> pick the k with the best silhouette; pass k to override after
    looking at the silhouette curve and the cluster profiles (report both)."""
    X = profile_matrix(slots, dates=dates)
    scores = {}
    for kk in k_range:
        if kk >= len(X):
            break
        km = KMeans(kk, n_init=20, random_state=random_state).fit(X)
        scores[kk] = silhouette_score(X, km.labels_)
    best_k = k or max(scores, key=scores.get)
    km = KMeans(best_k, n_init=20, random_state=random_state).fit(X)
    centers = pd.DataFrame(km.cluster_centers_, columns=X.columns)
    names = {i: f"C{i + 1} {name_cluster(centers.loc[i])}" for i in range(best_k)}
    pca = PCA(2, random_state=random_state).fit(X)
    xy = pca.transform(X)
    assign = pd.DataFrame({"camera_id": X.index, "cluster": [names[c] for c in km.labels_],
                           "pc1": xy[:, 0], "pc2": xy[:, 1]})
    long = centers.assign(cluster=[names[i] for i in range(best_k)]).melt(
        "cluster", var_name="col", value_name="rel")
    long["day_type"] = np.where(long["col"].str.startswith("we"), "weekend", "weekday")
    long["hour"] = long["col"].str[-2:].astype(int)
    return {"assign": assign, "centers": long.drop(columns="col"), "silhouette": scores,
            "k": best_k, "pca_var": pca.explained_variance_ratio_.tolist()}
