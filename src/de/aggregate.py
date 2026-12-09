"""Step 5 of data engineering: frames -> a complete camera x 10-minute table.

raw images -> frames (cleaned) -> slots (this file) -> ml_df (src/ml/features.py)

Missing data policy (as taught: impute inputs, never the target):
- invalid frames (frozen/blank/unreadable) become *missing*, not zero traffic
- the collection only runs 06:10-22:00, so the grid contains only slot times
  that exist in the data: nights are "not collected", not "missing"
- gaps of <= 30 min: linear interpolation inside the camera's own series
- longer gaps: median of the same camera, same hour, same day type ("mean by group")
- every imputed value is flagged; models are trained on observed slots only
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.utils import light_condition, log, solar_elevation

METRICS = ["n_car", "n_motorcycle", "n_bus", "n_truck", "n_bicycle", "n_pedestrian",
           "n_vehicle", "pcu", "occupancy"]


def short_gaps(s: pd.Series, max_len: int) -> pd.Series:
    """True where s is NaN inside a run of at most max_len consecutive NaNs."""
    na = s.isna()
    run_id = (na != na.shift()).cumsum()
    run_len = na.groupby(run_id).transform("size")
    return na & (run_len <= max_len)


def add_time_features(df: pd.DataFrame, ts_col: str = "slot_ts") -> pd.DataFrame:
    t = df[ts_col]
    df["date"] = t.dt.date.astype(str)
    df["hour"] = t.dt.hour
    df["slot_of_day"] = (t.dt.hour * 60 + t.dt.minute) // config.SLOT_MIN
    df["time_of_day"] = t.dt.hour + t.dt.minute / 60
    df["dow"] = t.dt.dayofweek
    df["day_name"] = t.dt.day_name().str.slice(0, 3)
    df["is_weekend"] = df["dow"] >= 5
    return df


def build_slots(frames: pd.DataFrame, fc: pd.DataFrame, cams: pd.DataFrame) -> pd.DataFrame:
    fr = frames[["frame_id", "camera_id", "slot_ts", "path", "valid", "brightness", "light"]]
    fr = fr.merge(fc.drop(columns="camera_id"), on="frame_id", how="left")

    # every slot time at which at least one camera delivered an image
    times = np.sort(fr["slot_ts"].unique())
    grid = pd.MultiIndex.from_product([sorted(cams["camera_id"]), times],
                                      names=["camera_id", "slot_ts"]).to_frame(index=False)
    s = grid.merge(fr, on=["camera_id", "slot_ts"], how="left")
    s["frame_status"] = np.select([s["frame_id"].isna(), ~s["valid"].fillna(False).astype(bool)],
                                  ["no_image", "invalid_image"], "ok")
    s["observed"] = s["pcu"].notna()
    s = add_time_features(s)

    # --- imputation of traffic metrics (inputs for analysis/dashboard only)
    s = s.sort_values(["camera_id", "slot_ts"]).reset_index(drop=True)
    s["imputation"] = np.where(s["observed"], "none", "missing")
    day = ["camera_id", "date"]                 # never interpolate across the night break
    short = s.groupby(day)["pcu"].transform(lambda x: short_gaps(x, config.MAX_INTERP_GAP))
    for m in METRICS:
        interp = s.groupby(day)[m].transform(lambda x: x.interpolate(limit_area="inside"))
        s.loc[short, m] = interp[short]
    s.loc[short & s["pcu"].notna(), "imputation"] = "interpolated"
    rest = s["pcu"].isna()
    keys = ["camera_id", "hour", "is_weekend"]
    for m in METRICS:
        med = s[s["observed"]].groupby(keys)[m].median().rename("_med")
        s = s.merge(med, left_on=keys, right_index=True, how="left")
        s.loc[rest, m] = s.loc[rest, "_med"]
        s = s.drop(columns="_med")
    s.loc[rest & s["pcu"].notna(), "imputation"] = "group_median"

    # --- context: light condition per slot (also for slots without images)
    geo = cams.set_index("camera_id")
    elev = solar_elevation(s["slot_ts"], s["camera_id"].map(geo["latitude"]),
                           s["camera_id"].map(geo["longitude"]))
    s["light"] = light_condition(elev)

    # --- congestion index: percentile of PCU within the camera's own week.
    # Cameras see different road widths/zoom, so raw counts are not comparable
    # between cameras; the percentile answers "how busy is it *for this road*".
    s["ci"] = s.groupby("camera_id")["pcu"].rank(pct=True)
    lo, hi = config.LEVEL_CUTS
    s["level"] = pd.cut(s["ci"], [-np.inf, lo, hi, np.inf], labels=config.LEVELS)
    s["moto_share"] = s["n_motorcycle"] / s["n_vehicle"].replace(0, np.nan)
    rep = s["imputation"].value_counts(normalize=True).mul(100).round(1).to_dict()
    log.info("slots: %s rows (%d cameras x %d slot times) | imputation %% %s",
             f"{len(s):,}", s["camera_id"].nunique(), s["slot_ts"].nunique(), rep)
    return s
