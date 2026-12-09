"""Step 1 of data engineering: build an inventory of every raw image.

The images are read straight from the zip (no 1.6 GB extraction needed) or from
an extracted folder. For each file we recover *which camera* and *when* it was
captured. The timestamp burned into the picture is NOT used: the sample frames
show camera clocks that disagree by more than 10 minutes and use five different
date formats, so the collection time (file name, else zip time) is the
reliable source.
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from src import config
from src.utils import log

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Timestamp patterns tried in order. Add one here if the file names differ.
TS_PATTERNS = [
    # 2026-08-25_09-30-00, 20260825_093000, 2026-08-25T09:30:00, 2026_08_25 0930
    re.compile(r"(?P<y>20\d{2})[-_.]?(?P<m>\d{2})[-_.]?(?P<d>\d{2})[T_ -]?"
               r"(?P<H>\d{2})[-_:.]?(?P<M>\d{2})(?:[-_:.]?(?P<S>\d{2}))?"),
    # 25-08-2026_09-30-00
    re.compile(r"(?P<d>\d{2})[-_.](?P<m>\d{2})[-_.](?P<y>20\d{2})[T_ -]?"
               r"(?P<H>\d{2})[-_:.]?(?P<M>\d{2})(?:[-_:.]?(?P<S>\d{2}))?"),
]
EPOCH = re.compile(r"(?<!\d)(1[6-9]\d{8})(?:\d{3})?(?!\d)")  # unix seconds (or ms)
CAM_IN_NAME = re.compile(r"(?:cam(?:era)?|cctv|id)[_-]?(\d{1,5})", re.I)


@dataclass
class ImageRef:
    relpath: str
    file_bytes: int
    zip_time: datetime | None


class ImageSource:
    """Uniform access to images in a zip archive or a folder."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.is_zip = self.path.suffix.lower() == ".zip"
        self._zf = zipfile.ZipFile(self.path) if self.is_zip else None

    def __iter__(self) -> Iterator[ImageRef]:
        if self.is_zip:
            for info in self._zf.infolist():
                if not info.is_dir() and info.filename.lower().endswith(IMG_EXT) \
                        and "__MACOSX" not in info.filename:
                    yield ImageRef(info.filename, info.file_size, datetime(*info.date_time))
        else:
            for p in sorted(self.path.rglob("*")):
                if p.suffix.lower() in IMG_EXT:
                    st = p.stat()
                    yield ImageRef(p.relative_to(self.path).as_posix(), st.st_size,
                                   datetime.fromtimestamp(st.st_mtime))

    def read_bytes(self, relpath: str) -> bytes:
        if self.is_zip:
            return self._zf.read(relpath)
        return (self.path / relpath).read_bytes()


def default_source() -> ImageSource:
    if config.IMAGES_ZIP.exists():
        return ImageSource(config.IMAGES_ZIP)
    if config.IMAGES_DIR.exists():
        return ImageSource(config.IMAGES_DIR)
    raise FileNotFoundError(f"Put cctv_images.zip into {config.RAW} (see README)")


def parse_camera_id(relpath: str, known_ids: set[int]) -> int | None:
    """Camera id from a folder name (e.g. '137/...') or the file name."""
    parts = Path(relpath).parts
    for part in reversed(parts[:-1]):            # nearest folder first
        if part.isdigit() and int(part) in known_ids:
            return int(part)
        m = CAM_IN_NAME.search(part)
        if m and int(m.group(1)) in known_ids:
            return int(m.group(1))
    stem = Path(relpath).stem
    m = CAM_IN_NAME.search(stem) or re.match(r"(\d{1,5})(?=[_-])", stem)
    if m and int(m.group(1)) in known_ids:
        return int(m.group(1))
    return None


def parse_timestamp(relpath: str) -> tuple[pd.Timestamp | None, str]:
    """Return (local Bangkok time, source of the timestamp)."""
    name = Path(relpath).name
    for pat in TS_PATTERNS:
        m = pat.search(name)
        if m:
            g = m.groupdict()
            try:
                return pd.Timestamp(int(g["y"]), int(g["m"]), int(g["d"]), int(g["H"]),
                                    int(g["M"]), int(g["S"] or 0)), "filename"
            except ValueError:
                continue
    m = EPOCH.search(name)
    if m:  # epochs are UTC -> convert to Bangkok local time
        ts = pd.Timestamp(int(m.group(1)), unit="s", tz="UTC").tz_convert(config.TZ)
        return ts.tz_localize(None), "epoch"
    return None, "none"


def build_inventory(source: ImageSource, known_ids: set[int]) -> pd.DataFrame:
    rows = []
    for ref in source:
        ts, ts_src = parse_timestamp(ref.relpath)
        if ts is None and ref.zip_time is not None:
            ts, ts_src = pd.Timestamp(ref.zip_time), "file_mtime"
        rows.append({"path": ref.relpath,
                     "camera_id": parse_camera_id(ref.relpath, known_ids),
                     "ts": ts, "ts_source": ts_src, "file_bytes": ref.file_bytes})
    inv = pd.DataFrame(rows)
    inv["camera_id"] = inv["camera_id"].astype("Int64")
    inv["ts"] = pd.to_datetime(inv["ts"])
    log.info("inventory: %s files, timestamp sources %s", f"{len(inv):,}",
             inv["ts_source"].value_counts().to_dict())
    return inv


def clean_inventory(inv: pd.DataFrame, cams: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop unusable rows and snap every frame to its 15-minute slot.

    Returns the cleaned inventory and a report used by the Data Quality page.
    """
    report = {"files_total": len(inv)}
    inv = inv.copy()
    bad_cam = inv["camera_id"].isna()
    bad_ts = inv["ts"].isna()
    report["unknown_camera"] = int(bad_cam.sum())
    report["no_timestamp"] = int(bad_ts.sum())
    report["empty_files"] = int((inv["file_bytes"] == 0).sum())
    inv = inv[~bad_cam & ~bad_ts & (inv["file_bytes"] > 0)].copy()
    inv["camera_id"] = inv["camera_id"].astype(int)

    inv = inv.sort_values(["camera_id", "ts"])
    inv_all = inv
    inv["slot_ts"] = inv["ts"].dt.round(config.SLOT)
    # two captures falling into the same slot -> keep the one closest to the slot
    inv["_off"] = (inv["ts"] - inv["slot_ts"]).abs()
    before = len(inv)
    inv = inv.sort_values(["camera_id", "slot_ts", "_off"]).drop_duplicates(
        ["camera_id", "slot_ts"], keep="first").drop(columns="_off")
    report["duplicate_slot"] = before - len(inv)

    # sampling interval per camera (sanity check: ~10 min)
    gaps = inv.groupby("camera_id")["ts"].diff().dt.total_seconds().div(60)
    report["median_interval_min"] = float(np.nanmedian(gaps)) if len(gaps) else None

    # reconcile against the image_count column of cctv_info.csv (before any de-duplication)
    counts = inv_all.groupby("camera_id").size().rename("n_inventory")
    rec = cams.set_index("camera_id")[["image_count"]].join(counts, how="left")
    report["cameras_with_count_mismatch"] = int((rec["image_count"] != rec["n_inventory"]).sum())
    report["files_clean"] = len(inv)
    inv = inv.reset_index(drop=True)
    inv.insert(0, "frame_id", np.arange(len(inv)))
    return inv, report


def check_timezone(frames: pd.DataFrame) -> dict:
    """Diagnostic only - never shifts anything automatically.

    Lesson learned on the real data: Bangkok images are about equally bright
    from 07:00 to 17:00, so "the brightest hour must be noon" is not a usable
    rule. The file-name time was confirmed against the clock burned into the
    images instead (e.g. file 08:25:53 vs overlay 08:25:52 -> local time).
    """
    by_hour = frames.groupby(frames["ts"].dt.hour)["brightness"].mean().round(1)
    log.info("mean brightness by hour: %s", by_hour.to_dict())
    return by_hour.to_dict()
