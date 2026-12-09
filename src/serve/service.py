"""Shared logic behind the REST API, the MCP server and the dashboard predictor.

Keeping it in one place means all three interfaces give identical answers.
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src import config
from src.utils import light_condition, solar_elevation


@lru_cache(maxsize=1)
def _data():
    ctx = pd.read_parquet(config.PROCESSED / "camera_context.parquet")
    slots = pd.read_parquet(config.PROCESSED / "slots_weather.parquet")
    return ctx, slots


@lru_cache(maxsize=4)
def load_bundle(feature_set: str = "planner") -> dict:
    return joblib.load(config.MODELS / f"congestion_{feature_set}.joblib")


def camera_ids() -> set[int]:
    return set(_data()[0]["camera_id"].astype(int))


def list_cameras(search: str | None = None, limit: int = 20) -> list[dict]:
    ctx = _data()[0]
    df = ctx[["camera_id", "name", "district", "road_class", "latitude", "longitude"]]
    if search:
        df = df[df["name"].str.contains(search, case=False, na=False)
                | df["district"].astype(str).str.contains(search, case=False, na=False)]
    return df.head(limit).replace({np.nan: None}).to_dict("records")


def hourly_profile(camera_id: int, weekend: bool = False) -> list[dict]:
    s = _data()[1]
    s = s[(s["camera_id"] == camera_id) & s["observed"] & (s["is_weekend"] == weekend)]
    g = s.groupby("hour").agg(vehicles=("n_vehicle", "mean"), pcu=("pcu", "mean"),
                              congestion_index=("ci", "mean"))
    return g.round(3).reset_index().to_dict("records")


def hotspots(hour: int, weekend: bool = False, n: int = 10) -> list[dict]:
    ctx, s = _data()
    s = s[s["observed"] & (s["hour"] == hour) & (s["is_weekend"] == weekend)]
    g = s.groupby("camera_id")["ci"].mean().nlargest(n).rename("congestion_index").reset_index()
    return g.merge(ctx[["camera_id", "name"]], on="camera_id").round(3).to_dict("records")


def feature_row(camera_id: int, when: pd.Timestamp, rain_mm: float = 0.0) -> pd.DataFrame:
    ctx, s = _data()
    c = ctx[ctx["camera_id"] == camera_id].iloc[0]
    tod = when.hour + when.minute / 60
    wx = s[s["hour"] == when.hour][["temperature_2m", "relative_humidity_2m", "cloud_cover"]].median()
    elev = solar_elevation(pd.Series([when]), c["latitude"], c["longitude"])
    row = {"camera_id": str(camera_id), "light": light_condition(elev)[0],
           "hour_sin": np.sin(2 * np.pi * tod / 24), "hour_cos": np.cos(2 * np.pi * tod / 24),
           "time_of_day": tod, "is_weekend": float(when.dayofweek >= 5), "dow": when.dayofweek,
           "precipitation": rain_mm, "is_raining": float(rain_mm >= config.RAIN_MM), **wx.to_dict()}
    for k in c.index:
        row.setdefault(k, c[k])
    return pd.DataFrame([row])


def predict(camera_id: int, when: str | pd.Timestamp, rain_mm: float = 0.0,
            feature_set: str = "planner") -> dict:
    b = load_bundle(feature_set)
    when = pd.Timestamp(when)
    X = feature_row(camera_id, when, rain_mm)
    for f in b["features"]:
        if f not in X:
            X[f] = np.nan
    X = X[b["features"]]
    for col in X.columns:
        if col not in ("camera_id", "light", "road_class"):
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
        else:
            X[col] = X[col].astype(object)
    proba = b["model"].predict_proba(X)[0]
    classes = list(b["model"].classes_)
    return {"camera_id": camera_id, "time": when.isoformat(), "rain_mm": rain_mm,
            "level": classes[int(np.argmax(proba))],
            "probabilities": {k: round(float(p), 3) for k, p in zip(classes, proba)},
            "model": b["model_name"]}
