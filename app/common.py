"""Shared helpers for the Streamlit app: data loading (cached), theme, banners."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

# ---------------------------------------------------------------- palette + Plotly template
# Defined once in src/viz/figures.py, shared with the LaTeX slides (scripts/export_figures.py).
from src.viz.figures import (BLUE, CONTEXT, GRID, INK, LEVEL_COLORS, MUTED, ORANGE,  # noqa: E402,F401
                             SEQ_SCALE, SERIES, SURFACE)
CLASS_ORDER = ["car", "motorcycle", "bus", "truck", "bicycle"]


def page(title: str, icon: str = "") -> None:
    st.set_page_config(page_title=f"{title} · BKK Traffic Pulse", layout="wide")
    if (config.DATA / "SYNTHETIC_DEMO").exists():
        st.warning("DEMO MODE - the numbers on this page come from SYNTHETIC data generated to "
                   "test the app. They are not findings. Run the real pipeline to replace them.")


def _pq(name: str, folder: Path = config.PROCESSED) -> pd.DataFrame | None:
    p = folder / name
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner="Loading traffic data ...")
def load() -> dict:
    d = {k: _pq(f"{k}.parquet") for k in
         ["camera_context", "slots_weather", "camera_clusters", "cluster_centers", "peak_hours",
          "direction_pairs", "anomalies", "rain_effect"]}
    d["frames"] = _pq("frames.parquet", config.INTERIM)
    rep = config.REPORTS / "pipeline_report.json"
    d["report"] = json.loads(rep.read_text()) if rep.exists() else {}
    res = config.REPORTS / "model_results.csv"
    d["model_results"] = pd.read_csv(res) if res.exists() else None
    audit = config.REPORTS / "metadata_audit.csv"
    d["audit"] = pd.read_csv(audit) if audit.exists() else None
    if d["slots_weather"] is None:
        st.error("No processed data found. Run `python -m src.pipeline all` "
                 "(or `python scripts/make_synthetic.py` for a demo).")
        st.stop()
    return d


def camera_picker(ctx: pd.DataFrame, key: str = "cam", default: int | None = None) -> int:
    opts = ctx.sort_values("camera_id")
    labels = dict(zip(opts["camera_id"], opts["label"]))
    ids = list(labels)
    idx = ids.index(default) if default in ids else 0
    return st.sidebar.selectbox("Camera", ids, index=idx, format_func=lambda i: labels[i], key=key)


def frame_image(path: str, frame_id: int | None = None):
    """Return the CCTV image with detection boxes, if the raw images are available."""
    try:
        import cv2
        from src.de.inventory import default_source
        from src.de.quality import decode
        img = decode(default_source().read_bytes(path))
    except Exception:
        return None
    if img is None:
        return None
    det_file = config.INTERIM / "detections"
    if frame_id is not None and det_file.exists():
        cam = path.split("/")[-2] if "/" in path else None
        f = det_file / f"cam_{cam}.parquet"
        if f.exists():
            d = pd.read_parquet(f)
            h, w = img.shape[:2]
            for r in d[d["frame_id"] == frame_id].itertuples():
                cv2.rectangle(img, (int(r.x1 * w), int(r.y1 * h)), (int(r.x2 * w), int(r.y2 * h)),
                              (214, 120, 42), 2)
                cv2.putText(img, r.cls, (int(r.x1 * w), int(r.y1 * h) - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (214, 120, 42), 1)
    return img[:, :, ::-1]


def fmt_hour(h: float) -> str:
    return f"{int(h):02d}:{int(round((h % 1) * 60)):02d}"
