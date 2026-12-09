"""Step 3 of data engineering: turn pixels into objects with a pretrained detector.

We use YOLO11 pretrained on COCO (transfer learning: the network already knows
cars, buses, trucks, motorcycles, bicycles and people). One row is written per
detected box, with coordinates normalised to 0..1 so cameras with different
resolutions are comparable. Results are written per camera, so a crashed Colab
session resumes where it stopped.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.de.inventory import ImageSource
from src.de.quality import decode
from src.utils import log


def load_model(weights: str = config.YOLO_WEIGHTS):
    from ultralytics import YOLO  # imported lazily: heavy dependency
    return YOLO(weights)


def detect_images(model, images: list[np.ndarray], keys: list) -> pd.DataFrame:
    res = model.predict(images, imgsz=config.YOLO_IMGSZ, conf=config.YOLO_CONF,
                        classes=list(config.COCO_KEEP), verbose=False)
    rows = []
    for key, r in zip(keys, res):
        h, w = r.orig_shape
        if len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        for (x1, y1, x2, y2), c, p in zip(xyxy, r.boxes.cls.cpu().numpy(),
                                         r.boxes.conf.cpu().numpy()):
            rows.append((key, config.COCO_KEEP[int(c)], float(p),
                         x1 / w, y1 / h, x2 / w, y2 / h))
    return pd.DataFrame(rows, columns=["frame_id", "cls", "conf", "x1", "y1", "x2", "y2"])


COLS = ["frame_id", "camera_id", "path", "cls", "conf", "x1", "y1", "x2", "y2"]


def run_detection(frames: pd.DataFrame, source: ImageSource, out_dir: Path = None,
                  model=None, batch: int = config.YOLO_BATCH) -> None:
    """Detect objects on all readable frames; one parquet file per camera.

    Incremental: a camera file lists the image paths already processed
    (marker rows with cls='_done'), so a crash or a re-built inventory only
    costs the images that are really new.
    """
    out_dir = Path(out_dir or config.INTERIM / "detections")
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = frames[frames["readable"]]
    cams = sorted(todo["camera_id"].unique())
    for i, cam in enumerate(cams, 1):
        out = out_dir / f"cam_{cam}.parquet"
        old = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=COLS)
        done = set(old["path"].dropna()) if "path" in old else set()
        if "path" not in old or old["path"].isna().any():
            raise RuntimeError(f"{out.name} has no image paths - run the inventory stage first (it migrates old files)")
        if not (old["cls"] == "_done").any() and len(old):
            done = _legacy_done(old, frames, cam)          # old files: every frame of the old run
        sub = todo[(todo["camera_id"] == cam) & ~todo["path"].isin(done)]
        if sub.empty:
            continue
        model = model or load_model()
        parts = []
        for s in range(0, len(sub), batch):
            chunk = sub.iloc[s:s + batch]
            imgs, keys = [], []
            for fid, path in zip(chunk["frame_id"], chunk["path"]):
                img = decode(source.read_bytes(path))
                if img is not None:
                    imgs.append(img)
                    keys.append(path)
            if imgs:
                parts.append(detect_images(model, imgs, keys))
        new = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS[2:])
        new = new.rename(columns={"frame_id": "path"})
        marks = pd.DataFrame({"path": sub["path"], "cls": "_done"})   # processed, even with 0 boxes
        new = pd.concat([new, marks], ignore_index=True)
        new["camera_id"] = cam
        new["frame_id"] = -1                      # ids are re-attached by path when loading
        keep_old = old if (old["cls"] == "_done").any() or old.empty else _legacy_mark(old, done, cam)
        allrows = pd.concat([keep_old[COLS], new[COLS]], ignore_index=True)
        allrows.to_parquet(out, index=False)
        log.info("[%d/%d] camera %s: %d new frames, %d boxes", i, len(cams), cam, len(sub),
                 int((new["cls"] != "_done").sum()))


def _legacy_done(old: pd.DataFrame, frames: pd.DataFrame, cam) -> set:
    """A file from the first run has no '_done' markers: it covered exactly the
    images of the old inventory, whose paths were attached by the migration.
    Images with zero boxes left no row, so we use the old inventory list."""
    lst = config.INTERIM / "detections" / f"cam_{cam}.done.txt"   # written by the migration
    if lst.exists():
        return set(lst.read_text(encoding="utf-8").splitlines())
    return set(old["path"].dropna())


def _legacy_mark(old: pd.DataFrame, done: set, cam) -> pd.DataFrame:
    marks = pd.DataFrame({"path": sorted(done), "cls": "_done", "camera_id": cam, "frame_id": -1})
    return pd.concat([old, marks], ignore_index=True)


def load_detections(out_dir: Path = None, frames: pd.DataFrame | None = None) -> pd.DataFrame:
    """All boxes; with `frames`, frame ids are re-attached by image path."""
    out_dir = Path(out_dir or config.INTERIM / "detections")
    files = sorted(out_dir.glob("cam_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no detection files in {out_dir}")
    det = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    det = det[det["cls"] != "_done"]
    if frames is not None and "path" in det:
        det["frame_id"] = det["path"].map(frames.set_index("path")["frame_id"])
        det = det.dropna(subset=["frame_id"])
        det["frame_id"] = det["frame_id"].astype(int)
    return det.reset_index(drop=True)
