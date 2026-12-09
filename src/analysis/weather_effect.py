"""Does rain change Bangkok traffic? A like-for-like comparison.

Naively comparing rainy vs dry hours is misleading: it rains mostly in the
late afternoon, which is also rush hour. So every rainy slot is compared with
the *same camera at the same time of day on dry days* (a matched baseline,
similar to a fixed-effects model). The bootstrap gives a confidence interval,
so we do not over-claim from one week of data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def attach_weather(slots: pd.DataFrame, hourly: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    s = slots.merge(grid[["camera_id", "grid_id"]], on="camera_id", how="left")
    s["wx_time"] = s["slot_ts"].dt.floor("h")
    wx = hourly.rename(columns={"time": "wx_time"})
    return s.merge(wx, on=["grid_id", "wx_time"], how="left")


def rain_effect(sw: pd.DataFrame, metrics=("pcu", "n_vehicle", "occupancy", "moto_share"),
                n_boot: int = 1000, seed: int = 0, thresholds=(0.5, 2.0)) -> pd.DataFrame:
    """Matched comparison for light (>=0.5 mm/h) and steady (>=2 mm/h) rain."""
    parts = []
    for thr in thresholds:
        s = sw.assign(is_raining=sw["precipitation"] >= thr)
        parts.append(_rain_effect(s, metrics, n_boot, seed).assign(threshold_mm=thr))
    return pd.concat(parts, ignore_index=True)


def _rain_effect(sw: pd.DataFrame, metrics, n_boot: int, seed: int) -> pd.DataFrame:
    s = sw[sw["observed"] & sw["precipitation"].notna()].copy()
    keys = ["camera_id", "slot_of_day", "is_weekend"]
    rng = np.random.default_rng(seed)
    out = []
    for m in metrics:
        base = s[~s["is_raining"]].groupby(keys)[m].median().rename("base")
        r = s[s["is_raining"]].join(base, on=keys).dropna(subset=["base", m])
        if r.empty:
            continue
        y, b = r[m].to_numpy(), r["base"].to_numpy()
        absolute = m == "moto_share"
        stat = (lambda i: (y[i] - b[i]).mean()) if absolute else \
            (lambda i: y[i].sum() / b[i].sum() - 1)          # ratio of means: robust to tiny bases
        idx = np.arange(len(y))
        boots = [stat(rng.choice(idx, len(idx))) for _ in range(n_boot)]
        out.append({"metric": m, "n_rainy_slots": len(r), "change": stat(idx),
                    "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5),
                    "unit": "percentage points" if absolute else "relative"})
    return pd.DataFrame(out)


def rain_profile(sw: pd.DataFrame, metric: str = "occupancy", threshold: float = 2.0) -> pd.DataFrame:
    """Hourly relative traffic on rainy vs dry hours (for the dashboard)."""
    s = sw[sw["observed"] & sw["precipitation"].notna()]
    s = s.assign(is_raining=s["precipitation"] >= threshold)
    s = s.assign(rel=s[metric] / s.groupby("camera_id")[metric].transform("mean"),
                 weather=np.where(s["is_raining"], "rain", "dry"))
    return s.groupby(["weather", "hour"])["rel"].mean().reset_index()


def pm25_vs_traffic(sw: pd.DataFrame) -> pd.DataFrame:
    """City-wide hourly series: relative traffic and PM2.5 (descriptive only)."""
    s = sw[sw["observed"]]
    s = s.assign(rel=s["pcu"] / s.groupby("camera_id")["pcu"].transform("mean"))
    return s.groupby("wx_time").agg(traffic=("rel", "mean"), pm2_5=("pm2_5", "mean"),
                                    precipitation=("precipitation", "mean")).reset_index()


def rain_threshold_note() -> str:
    return ("light rain = model precipitation >= 0.5 mm/h, steady rain >= 2 mm/h "
            "(hourly, ~25 km weather model: local thunderstorms are smoothed out)")
