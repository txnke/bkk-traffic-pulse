"""Incident candidates: slots far busier than normal for that camera and time.

Uses the IQR rule from the data-preparation lecture, but per camera and hour:
a slot is unusual if it exceeds Q3 + 1.5 x IQR of the same camera, same hour,
same day type. Here outliers are *not* errors to delete - they are the
interesting events (accidents, flooding, events), shown with their image.
"""
from __future__ import annotations

import pandas as pd


def find_anomalies(slots: pd.DataFrame, metric: str = "pcu", k: float = 1.5,
                   min_value: float | None = None, min_baseline: float = 2.0) -> pd.DataFrame:
    """PCU, not occupancy: on the real data one bus right in front of the lens
    gave 'occupancy = 100%' with 3 vehicles in view. A baseline of at least
    2 car-equivalents avoids '50x normal' on nearly empty roads."""
    s = slots[slots["observed"]].copy()
    keys = ["camera_id", "hour", "is_weekend"]
    g = s.groupby(keys)[metric]
    s["q1"], s["q3"] = g.transform(lambda x: x.quantile(.25)), g.transform(lambda x: x.quantile(.75))
    s["median_same_hour"] = g.transform("median")
    s["upper"] = s["q3"] + k * (s["q3"] - s["q1"])
    s["n_same_hour"] = g.transform("size")
    a = s[(s[metric] > s["upper"]) & (s["n_same_hour"] >= 8) & (s["median_same_hour"] >= min_baseline)]
    if min_value is not None:
        a = a[a[metric] >= min_value]
    a = a.assign(excess=a[metric] / a["median_same_hour"].where(a["median_same_hour"] > 0))
    cols = ["camera_id", "slot_ts", metric, "median_same_hour", "excess", "path", "light"]
    return a.sort_values("excess", ascending=False)[[c for c in cols if c in a]]
