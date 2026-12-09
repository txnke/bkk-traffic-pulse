"""Build the machine-learning table: slots -> ml_df.

Task: predict the congestion level (Low / Medium / High) of a camera in a
15-minute slot. Two framings answer two business questions:
  planner : "How busy will Ratchada be on Friday 18:00 if it rains?"
            -> calendar + weather + location context only
  nowcast : "How busy will it be in the next 10 minutes?"
            -> additionally the recent past of the same camera (lags)

Leakage guards (temporal infidelity from the lecture):
- target thresholds per camera are computed on the TRAINING days only
- lags only look backwards in time
- detector outputs of the same slot (counts, occupancy) are never features
- rows whose target was imputed are dropped (never impute the target)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

CAT = ["camera_id", "light", "road_class"]
CALENDAR = ["hour_sin", "hour_cos", "time_of_day", "is_weekend", "dow"]
WEATHER = ["precipitation", "is_raining", "temperature_2m", "relative_humidity_2m", "cloud_cover"]
CONTEXT = ["lanes", "maxspeed", "oneway", "cams_at_site", "population",
           "n_school_500m", "n_hospital_500m", "n_mall_market_500m", "n_rail_station_1000m",
           "n_bus_stop_300m", "n_traffic_signal_300m", "dist_rail_station_m"]
LAGS = ["lag_10m", "lag_1h", "lag_1d", "mean_last_1h"]

FEATURE_SETS = {
    "planner": CAT + CALENDAR + WEATHER + CONTEXT,
    "nowcast": CAT + CALENDAR + WEATHER + CONTEXT + LAGS,
    # spatial generalisation: can location context replace knowing the camera?
    "unseen_camera": [c for c in CAT if c != "camera_id"] + CALENDAR + WEATHER + CONTEXT,
}


def split_days(slots: pd.DataFrame, n_test_days: int = 1) -> tuple[list[str], list[str]]:
    """Last (nearly) complete day(s) = test; earlier days = training.

    The real collection runs Tue 25 Aug -> Mon 31 Aug, 06:10-22:00 each day,
    so the test day is Monday 31 Aug: a weekday with both rush hours, while
    training still contains the weekend.
    """
    counts = slots.groupby("date")["slot_ts"].nunique()
    full = counts[counts >= 0.75 * counts.max()].index.tolist()
    test = full[-n_test_days:]
    train = [d for d in counts.index if d not in test]
    return train, test


def make_ml_df(sw: pd.DataFrame, context: pd.DataFrame, train_days: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = sw.sort_values(["camera_id", "slot_ts"]).reset_index(drop=True)
    df["hour_sin"] = np.sin(2 * np.pi * df["time_of_day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["time_of_day"] / 24)

    train_obs = df["observed"] & df["date"].isin(train_days)
    # per-camera scale and thresholds learned on training days only
    stats = df[train_obs].groupby("camera_id")["pcu"].agg(
        mean_pcu="mean",
        cut_lo=lambda x: x.quantile(config.LEVEL_CUTS[0]),
        cut_hi=lambda x: x.quantile(config.LEVEL_CUTS[1]))
    df = df.join(stats, on="camera_id")
    rel = df["pcu"] / df["mean_pcu"]
    rel_obs = rel.where(df["observed"])          # lags use measured values only
    # time-based lags: "the value exactly 10 min / 1 h / 1 day earlier" (the grid
    # has a night break, so counting rows backwards would cross it silently)
    past = df[["camera_id", "slot_ts"]].assign(v=rel_obs)
    for name, delta in [("lag_10m", "10min"), ("lag_1h", "1h"), ("lag_1d", "1D")]:
        look = df[["camera_id", "slot_ts"]].assign(slot_ts=df["slot_ts"] - pd.Timedelta(delta))
        df[name] = look.merge(past, on=["camera_id", "slot_ts"], how="left")["v"].to_numpy()
    roll = (past.set_index("slot_ts").groupby("camera_id")["v"]
            .rolling("60min", closed="left", min_periods=2).mean())
    # df is sorted by camera, then time -> same row order as the grouped rolling result
    df["mean_last_1h"] = roll.to_numpy()

    df["target"] = np.select([df["pcu"] <= df["cut_lo"], df["pcu"] <= df["cut_hi"]],
                             config.LEVELS[:2], config.LEVELS[2])
    df = df.merge(context, on="camera_id", how="left", suffixes=("", "_ctx"))
    ml = df[df["observed"]].copy()                # never train on an imputed target
    ml["split"] = np.where(ml["date"].isin(train_days), "train", "test")
    ml["camera_id"] = ml["camera_id"].astype(str)
    for c in ["is_weekend", "is_raining", "oneway"]:
        if c in ml:
            ml[c] = ml[c].astype(float)
    for c in set(sum(FEATURE_SETS.values(), [])) - set(ml.columns):
        ml[c] = np.nan                            # missing external source -> imputed later
    return ml, stats.reset_index()
