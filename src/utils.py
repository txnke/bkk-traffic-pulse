"""Small shared helpers: geo distance, sun position, parquet IO, logging."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("bkk")

EARTH_R = 6_371_000.0


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres (vectorised, works with arrays)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def solar_elevation(ts_local: pd.Series, lat, lon, utc_offset_h: float = 7.0) -> np.ndarray:
    """Approximate sun elevation in degrees (NOAA formula, error < 1 degree).

    Used to label each frame as day / twilight / night objectively instead of
    guessing from the clock: sunset in Bangkok shifts during the year.
    """
    ts = pd.to_datetime(ts_local)
    doy = ts.dt.dayofyear.to_numpy()
    hour = (ts.dt.hour + ts.dt.minute / 60 + ts.dt.second / 3600).to_numpy()
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
            - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                       - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    tst = hour * 60 + eqtime + 4 * np.asarray(lon) - 60 * utc_offset_h
    ha = np.radians(tst / 4 - 180)
    lat_r = np.radians(np.asarray(lat))
    cos_zen = np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.cos(ha)
    return 90 - np.degrees(np.arccos(np.clip(cos_zen, -1, 1)))


def light_condition(elev_deg) -> np.ndarray:
    """Day (sun > 6 deg), twilight (-6..6 deg), night (< -6 deg)."""
    e = np.asarray(elev_deg)
    return np.select([e > 6, e > -6], ["day", "twilight"], "night")


def read_pq(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run the earlier pipeline stage first")
    return pd.read_parquet(path)


def write_pq(df: pd.DataFrame, path: Path) -> Path:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log.info("wrote %s (%s rows)", Path(path).name, f"{len(df):,}")
    return Path(path)
