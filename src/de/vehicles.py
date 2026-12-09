"""Step 4 of data engineering: from raw boxes to clean per-frame traffic counts.

Raw detector output is noisy in three systematic ways that we found on the
sample frames, and each gets a data-driven fix per camera:

1. Parked vehicles: a car parked in view is "traffic" in every frame.
   -> boxes that sit in the same place in >=30% of frames are marked static.
2. Riders: small motorcycles are often detected only as a "person".
   -> a person overlapping a motorcycle box is its rider (not counted twice);
      a person standing inside the road area is counted as a motorcycle.
3. Where is the road?  -> learned from where vehicles' wheels touch the image
   (bottom-centre of all vehicle boxes over the whole week), no manual masks.

Output: one row per frame with counts per class, Passenger Car Units (PCU)
and occupancy (share of the road area covered by moving vehicles).
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from src import config
from src.utils import log

G = config.ROAD_GRID
MOTOR_CLASSES = ["car", "motorcycle", "bus", "truck", "bicycle"]


def road_mask(veh: pd.DataFrame, n_frames: int) -> np.ndarray:
    """Grid of cells where vehicle wheels were observed (dilated by one cell)."""
    if veh.empty:
        m = np.zeros((G, G), np.uint8)
        m[int(G * 0.3):, :] = 1                      # fallback: lower 70% of image
        return m
    cx = ((veh["x1"] + veh["x2"]) / 2).clip(0, 0.999)
    by = veh["y2"].clip(0, 0.999)
    hist = np.zeros((G, G), np.int32)
    np.add.at(hist, ((by * G).astype(int), (cx * G).astype(int)), 1)
    m = (hist >= max(2, 0.005 * n_frames)).astype(np.uint8)
    return cv2.dilate(m, np.ones((3, 3), np.uint8))


def static_flags(veh: pd.DataFrame, n_frames: int) -> pd.Series:
    """True for boxes that occupy the same position in many frames (parked)."""
    flags = pd.Series(False, index=veh.index)
    if veh.empty or n_frames == 0:
        return flags
    cx, cy = (veh["x1"] + veh["x2"]) / 2, (veh["y1"] + veh["y2"]) / 2
    w, h = veh["x2"] - veh["x1"], veh["y2"] - veh["y1"]
    b = config.STATIC_BIN
    for off in (0.0, b / 2):                         # two grids: no bin-edge misses
        key = pd.Series(list(zip(((cx + off) // b).astype(int), ((cy + off) // b).astype(int),
                                 (w // b).astype(int), (h // b).astype(int))), index=veh.index)
        share = veh.groupby(key)["frame_id"].transform("nunique") / n_frames
        flags |= share >= config.STATIC_MIN_SHARE
    return flags


def assign_persons(per: pd.DataFrame, two: pd.DataFrame, mask: np.ndarray) -> pd.Series:
    """Label each person box: 'rider' (on a detected 2-wheeler), 'motorcycle'
    (on the road, bike missed by the detector) or 'pedestrian'."""
    lab = pd.Series("pedestrian", index=per.index, dtype=object)
    if per.empty:
        return lab
    pcx, pby = (per["x1"] + per["x2"]) / 2, per["y2"]
    if not two.empty:
        m = per[["frame_id"]].assign(pi=per.index, pcx=pcx, pby=pby, py1=per["y1"]).merge(
            two[["frame_id", "x1", "y1", "x2", "y2"]], on="frame_id")
        wpad = 0.3 * (m["x2"] - m["x1"])
        hit = ((m["pcx"] >= m["x1"] - wpad) & (m["pcx"] <= m["x2"] + wpad)
               & (m["pby"] >= m["y1"]) & (m["py1"] <= m["y2"]))
        lab.loc[m.loc[hit, "pi"].unique()] = "rider"
    if config.PERSON_ON_ROAD_AS_MOTORCYCLE:
        on_road = mask[(pby.clip(0, .999) * G).astype(int), (pcx.clip(0, .999) * G).astype(int)] == 1
        lab[(lab == "pedestrian") & on_road] = "motorcycle"
    return lab


def occupancy(boxes: pd.DataFrame, mask: np.ndarray) -> pd.Series:
    """Share of road cells covered by at least one moving-vehicle box."""
    road_cells = mask.sum()
    out = {}
    if road_cells == 0:
        return pd.Series(dtype=float)
    for fid, g in boxes.groupby("frame_id"):
        cover = np.zeros((G, G), bool)
        for x1, y1, x2, y2 in g[["x1", "y1", "x2", "y2"]].to_numpy():
            c0, c1 = int(np.floor(x1 * G)), int(np.ceil(x2 * G))
            r0, r1 = int(np.floor(y1 * G)), int(np.ceil(y2 * G))
            cover[max(r0, 0):min(r1, G), max(c0, 0):min(c1, G)] = True
        out[fid] = (cover & (mask == 1)).sum() / road_cells
    return pd.Series(out, dtype=float)


def frame_counts(det: pd.DataFrame, frames: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aggregate boxes to one row per frame. Frames without boxes get zeros."""
    rows, masks = [], {}
    valid = frames[frames["valid"]]
    n_by_cam = valid.groupby("camera_id").size()
    det = det[det["frame_id"].isin(valid["frame_id"])]
    for cam, d in det.groupby("camera_id"):
        n = int(n_by_cam.get(cam, 0))
        veh = d[d["cls"].isin(MOTOR_CLASSES)]
        mask = road_mask(veh, n)
        masks[int(cam)] = mask
        stat = static_flags(veh, n)
        moving = veh[~stat]
        per = d[d["cls"] == "person"]
        plab = assign_persons(per, moving[moving["cls"].isin(["motorcycle", "bicycle"])], mask)
        keep = plab != "rider"
        lab = pd.concat([moving["cls"], plab[keep]])
        fids = pd.concat([moving["frame_id"], per.loc[keep, "frame_id"]])
        if lab.empty:
            continue                      # no boxes at all: zeros are filled in below
        counts = pd.crosstab(fids, lab)
        counts["n_static"] = veh[stat].groupby("frame_id").size()
        counts["n_person_as_moto"] = per.loc[plab == "motorcycle"].groupby("frame_id").size()
        counts["occupancy"] = occupancy(moving, mask)
        counts["camera_id"] = cam
        rows.append(counts)
    fc = pd.concat(rows) if rows else pd.DataFrame()
    fc.index.name = "frame_id"
    fc = fc.reset_index()

    # every valid frame must appear: no boxes = genuinely zero traffic
    base = valid[["frame_id", "camera_id"]]
    fc = base.merge(fc.drop(columns="camera_id", errors="ignore"), on="frame_id", how="left")
    for c in MOTOR_CLASSES + ["pedestrian", "n_static", "n_person_as_moto"]:
        if c not in fc:
            fc[c] = 0
        fc[c] = fc[c].fillna(0).astype(int)
    fc["occupancy"] = fc["occupancy"].fillna(0.0) if "occupancy" in fc else 0.0
    fc = fc.rename(columns={c: f"n_{c}" for c in MOTOR_CLASSES + ["pedestrian"]})
    fc["n_vehicle"] = fc[[f"n_{c}" for c in MOTOR_CLASSES]].sum(1)
    fc["pcu"] = sum(fc[f"n_{c}"] * config.PCU[c] for c in MOTOR_CLASSES)
    log.info("frame counts: %s frames, mean %.1f vehicles/frame, %.1f%% of motorcycles "
             "recovered from 'person' boxes", f"{len(fc):,}", fc["n_vehicle"].mean(),
             100 * fc["n_person_as_moto"].sum() / max(fc["n_motorcycle"].sum(), 1))
    return fc, masks
