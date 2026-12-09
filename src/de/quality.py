"""Step 2 of data engineering: image quality metrics and integrity checks.

Each frame gets objective numbers describing *how usable* it is:
brightness, contrast, sharpness (blur), glare, and two hashes:
  md5   - identical bytes  -> frozen feed (camera re-sends the same picture)
  dhash - perceptual hash  -> camera view moved / placeholder pictures
Frames are then flagged, never silently deleted, so every removal is traceable.
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import config
from src.de.inventory import ImageSource
from src.utils import light_condition, log, solar_elevation

_SRC: ImageSource | None = None


def _init(path: str) -> None:
    global _SRC
    _SRC = ImageSource(Path(path))


def dhash64(gray: np.ndarray) -> int:
    """Difference hash: 64 bits describing coarse image structure."""
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">i8")[0])   # signed int64 fits parquet


def decode(buf: bytes) -> np.ndarray | None:
    arr = np.frombuffer(buf, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None


def frame_metrics(img: np.ndarray) -> dict:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, w = gray.shape
    b, g, r = [c.astype(np.float32) for c in cv2.split(img)]
    rg, yb = r - g, 0.5 * (r + g) - b
    return {
        "width": w, "height": h,
        "brightness": float(hsv[..., 2].mean()),
        "contrast": float(gray.std()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "glare_frac": float((gray >= 250).mean()),
        "dark_frac": float((gray <= 20).mean()),
        "saturation": float(hsv[..., 1].mean()),
        # Hasler & Suesstrunk colourfulness: night/IR frames are almost grey
        "colorfulness": float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())),
        "dhash": dhash64(gray),
    }


def _one(path: str) -> dict:
    out = {"path": path, "dhash": 0}   # 0 keeps the column int64 (no float precision loss)
    try:
        buf = _SRC.read_bytes(path)
        out["md5"] = hashlib.md5(buf).hexdigest()
        img = decode(buf)
        if img is None:
            raise ValueError("decode failed")
        out.update(frame_metrics(img))
        out["readable"] = True
    except Exception as e:  # corrupted / truncated jpeg
        out["readable"] = False
        out["error"] = str(e)[:100]
    return out


METRIC_COLS = ["md5", "width", "height", "brightness", "contrast", "sharpness", "glare_frac",
               "dark_frac", "saturation", "colorfulness", "dhash", "readable", "error"]


def compute_quality(inv: pd.DataFrame, source_path: Path, workers: int = 4,
                    reuse: pd.DataFrame | None = None) -> pd.DataFrame:
    """Measure every image once. Images already measured in an earlier run
    (`reuse`, matched by path) are not opened again."""
    parts = []
    todo = inv["path"]
    if reuse is not None and "path" in reuse:
        keep = reuse[reuse["path"].isin(inv["path"])][["path"] + [c for c in METRIC_COLS if c in reuse]]
        parts.append(keep)
        todo = inv.loc[~inv["path"].isin(keep["path"]), "path"]
        log.info("quality: reusing %s measured images, measuring %s new", f"{len(keep):,}", f"{len(todo):,}")
    if len(todo):
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(str(source_path),)) as ex:
            parts.append(pd.DataFrame(list(ex.map(_one, todo.tolist(), chunksize=256))))
    q = pd.concat(parts, ignore_index=True)
    q["dhash"] = q["dhash"].fillna(0).astype("int64")
    q["readable"] = q["readable"].fillna(False).astype(bool)
    log.info("quality: %s frames, %s unreadable", f"{len(q):,}", int((~q['readable']).sum()))
    return inv.merge(q, on="path", how="left")


def to_bits(hashes) -> np.ndarray:
    """int64 hashes -> (n, 64) array of 0/1 bits."""
    u = np.asarray(hashes, dtype=np.int64).view(np.uint64)
    return ((u[:, None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)).astype(np.uint8)


def flag_frames(fr: pd.DataFrame, cams: pd.DataFrame) -> pd.DataFrame:
    """Add data-quality flags and the light condition to every frame."""
    fr = fr.sort_values(["camera_id", "ts"]).copy()
    fr["readable"] = fr["readable"].fillna(False).astype(bool)
    fr["is_blank"] = fr["readable"] & (fr["contrast"] < config.BLANK_STD)

    # frozen feed = byte-identical to the previous frame of the same camera
    prev = fr.groupby("camera_id")["md5"].shift()
    fr["is_frozen"] = fr["md5"].notna() & (fr["md5"] == prev)

    # placeholder ("camera offline" picture) = same bytes appear at >1 camera
    n_cams = fr.groupby("md5")["camera_id"].transform("nunique")
    fr["is_placeholder"] = fr["md5"].notna() & (n_cams > 1)

    # sun elevation -> day / twilight / night (objective, location-aware)
    geo = cams.set_index("camera_id")[["latitude", "longitude"]]
    lat = fr["camera_id"].map(geo["latitude"])
    lon = fr["camera_id"].map(geo["longitude"])
    fr["sun_elev"] = solar_elevation(fr["ts"], lat, lon)
    fr["light"] = light_condition(fr["sun_elev"])

    # view shift: daytime frames far from the camera's typical daytime layout
    fr["view_dist"] = np.nan
    day = fr["readable"] & (fr["light"] == "day") & fr["dhash"].notna()
    for cam, idx in fr[day].groupby("camera_id").groups.items():
        bits = to_bits(fr.loc[idx, "dhash"].astype("int64").to_numpy())
        ref_bits = (bits.mean(0) >= 0.5).astype(np.uint8)          # bitwise majority
        fr.loc[idx, "view_dist"] = (bits != ref_bits).sum(1)
    fr["is_view_shift"] = fr["view_dist"] > config.VIEW_SHIFT_BITS

    fr["valid"] = fr["readable"] & ~fr["is_blank"] & ~fr["is_frozen"] & ~fr["is_placeholder"]
    log.info("valid frames: %.1f%% | frozen %d | blank %d | placeholder %d | view-shift %d",
             100 * fr["valid"].mean(), fr["is_frozen"].sum(), fr["is_blank"].sum(),
             fr["is_placeholder"].sum(), fr["is_view_shift"].sum())
    return fr
