"""External source 1: hourly weather and air quality from the Open-Meteo REST API.

Open-Meteo is free and needs no key. One request covers several coordinates
(comma-separated), so cameras are snapped to a 0.05 degree grid (~5 km) and each
grid point is requested once. Note: model weather has a resolution of a few
km, so it describes the area, not the exact street corner.
"""
from __future__ import annotations

import pandas as pd

from src import config
from src.scraping.common import fetch
from src.utils import log

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "rain",
                "cloud_cover", "wind_speed_10m", "weather_code"]
AIR_VARS = ["pm2_5", "pm10", "nitrogen_dioxide", "carbon_monoxide"]
GRID = 0.05


def camera_grid(cams: pd.DataFrame) -> pd.DataFrame:
    g = cams[["camera_id"]].copy()
    g["grid_lat"] = (cams["latitude"] / GRID).round() * GRID
    g["grid_lon"] = (cams["longitude"] / GRID).round() * GRID
    g["grid_id"] = g.groupby(["grid_lat", "grid_lon"]).ngroup()
    return g.round({"grid_lat": 3, "grid_lon": 3})


def _to_frame(payload, grid: pd.DataFrame) -> pd.DataFrame:
    """Open-Meteo returns a dict for one location and a list for several."""
    items = payload if isinstance(payload, list) else [payload]
    pts = grid.drop_duplicates("grid_id").sort_values("grid_id")
    out = []
    for (_, pt), item in zip(pts.iterrows(), items):
        h = pd.DataFrame(item["hourly"])
        h["time"] = pd.to_datetime(h["time"])
        h["grid_id"] = pt["grid_id"]
        out.append(h)
    return pd.concat(out, ignore_index=True)


def fetch_hourly(url: str, variables: list[str], grid: pd.DataFrame,
                 start: str, end: str) -> pd.DataFrame:
    pts = grid.drop_duplicates("grid_id").sort_values("grid_id")
    params = {"latitude": ",".join(map(str, pts["grid_lat"])),
              "longitude": ",".join(map(str, pts["grid_lon"])),
              "start_date": start, "end_date": end,
              "hourly": ",".join(variables), "timezone": config.TZ}
    return _to_frame(fetch(url, params=params), grid)


def scrape_weather(cams: pd.DataFrame, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    grid = camera_grid(cams)
    wx = fetch_hourly(WEATHER_URL, WEATHER_VARS, grid, start, end)
    try:                       # air quality is a bonus: never block the weather data
        air = fetch_hourly(AIR_URL, AIR_VARS, grid, start, end)
        hourly = wx.merge(air, on=["grid_id", "time"], how="left")
    except Exception as e:
        log.warning("air-quality API failed (%s) - continuing without PM2.5", e)
        hourly = wx.assign(**{v: float("nan") for v in AIR_VARS})
    hourly["is_raining"] = hourly["precipitation"] >= config.RAIN_MM
    log.info("weather: %d grid points x %d hours, %.1f%% rainy hours",
             hourly["grid_id"].nunique(), hourly["time"].nunique(), 100 * hourly["is_raining"].mean())
    return hourly, grid
