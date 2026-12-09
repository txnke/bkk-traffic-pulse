"""Temporal and spatial traffic patterns (Component 2: data science).

All functions take the `slots` table (camera x 10 min) and return tidy
DataFrames that both the notebook and the Streamlit app plot.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OBS = "observed"   # use measured values only for statistics, imputed only for display


def city_profile(slots: pd.DataFrame, metric: str = "pcu") -> pd.DataFrame:
    """Average over cameras of each camera's *relative* traffic by time of day.

    Every camera is first divided by its own weekly mean, so a wide highway
    does not dominate a small street: 1.0 = normal for that camera.
    """
    s = slots[slots[OBS]].copy()
    s["rel"] = s[metric] / s.groupby("camera_id")[metric].transform("mean")
    return (s.groupby(["is_weekend", "time_of_day"])["rel"]
            .agg(mean="mean", q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75))
            .reset_index())


def peak_hours(slots: pd.DataFrame, metric: str = "pcu") -> pd.DataFrame:
    """Morning and evening peak time per camera (weekdays, smoothed hourly)."""
    s = slots[slots[OBS] & ~slots["is_weekend"]]
    h = s.groupby(["camera_id", "hour"])[metric].mean().unstack()
    h = h.T.rolling(3, center=True, min_periods=1).mean().T
    am = h.loc[:, 5:11].idxmax(1).rename("am_peak_hour")
    pm = h.loc[:, 14:21].idxmax(1).rename("pm_peak_hour")
    ratio = (h.loc[:, 6:9].mean(1) / h.loc[:, 16:19].mean(1)).rename("am_pm_ratio")
    return pd.concat([am, pm, ratio], axis=1).reset_index()


def mode_share_by_hour(slots: pd.DataFrame) -> pd.DataFrame:
    cols = ["n_car", "n_motorcycle", "n_bus", "n_truck", "n_bicycle"]
    s = slots[slots[OBS]].groupby("hour")[cols].sum()
    share = s.div(s.sum(1), axis=0).reset_index().melt("hour", var_name="class", value_name="share")
    share["class"] = share["class"].str.replace("n_", "")
    return share


def weekday_weekend(slots: pd.DataFrame, metric: str = "pcu") -> pd.DataFrame:
    """Per camera: weekend traffic relative to weekdays (same hours)."""
    s = slots[slots[OBS] & slots["hour"].between(7, 21)]
    g = s.groupby(["camera_id", "is_weekend"])[metric].mean().unstack()
    g.columns = ["weekday", "weekend"]
    g["weekend_vs_weekday"] = g["weekend"] / g["weekday"] - 1
    return g.reset_index()


def direction_pairs(slots: pd.DataFrame, cams: pd.DataFrame, metric: str = "pcu") -> pd.DataFrame:
    """Cameras at the same site watching different approaches.

    For commuter corridors we expect the inbound approach to peak in the
    morning and the outbound one in the evening: the AM/PM ratio tells which
    is which without any manual labelling.
    """
    multi = cams[cams["cams_at_site"] > 1][["camera_id", "site_id", "name", "from_place", "to_place"]]
    s = slots[slots[OBS] & ~slots["is_weekend"] & slots["camera_id"].isin(multi["camera_id"])]
    s = s.assign(rel=s[metric] / s.groupby("camera_id")[metric].transform("mean"))
    prof = s.groupby(["camera_id", "hour"])["rel"].mean().reset_index()
    prof = prof.merge(multi, on="camera_id")
    prof["approach"] = (prof["camera_id"].astype(str) + ": from "
                        + prof["from_place"].fillna("?") + " → " + prof["to_place"].fillna("?"))
    return prof


def busiest(slots: pd.DataFrame, cams: pd.DataFrame, hour: int | None = None,
            weekend: bool | None = None, metric: str = "occupancy", n: int = 10) -> pd.DataFrame:
    s = slots[slots[OBS]]
    if hour is not None:
        s = s[s["hour"] == hour]
    if weekend is not None:
        s = s[s["is_weekend"] == weekend]
    g = s.groupby("camera_id").agg(value=(metric, "mean"), ci=("ci", "mean")).reset_index()
    return g.merge(cams[["camera_id", "label"]], on="camera_id").nlargest(n, "value")


def daily_heatmap(slots: pd.DataFrame, camera_id: int, metric: str = "pcu") -> pd.DataFrame:
    s = slots[slots["camera_id"] == camera_id]
    return s.pivot_table(index="date", columns="hour", values=metric, aggfunc="mean")


def summary_numbers(slots: pd.DataFrame) -> dict:
    o = slots[slots[OBS]]
    prof = city_profile(slots)
    wd = prof[~prof["is_weekend"]]
    am = wd[wd["time_of_day"].between(5, 11)].nlargest(1, "mean")["time_of_day"]
    pm = wd[wd["time_of_day"].between(14, 21)].nlargest(1, "mean")["time_of_day"]
    return {"cameras": int(slots["camera_id"].nunique()),
            "observed_slots": int(len(o)),
            "coverage_pct": float(100 * slots[OBS].mean()),
            "vehicles_counted": int(o["n_vehicle"].sum()),
            "moto_share_pct": float(100 * o["n_motorcycle"].sum() / max(o["n_vehicle"].sum(), 1)),
            "am_peak": float(am.iloc[0]) if len(am) else np.nan,
            "pm_peak": float(pm.iloc[0]) if len(pm) else np.nan}
