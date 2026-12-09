"""Export the dashboard's figures as vector PDFs for the LaTeX slides.

    python scripts/export_figures.py            # -> slides/figures/*.pdf (+ cctv_*.jpg)

Uses the same functions as the Streamlit app (src/viz/figures.py), so the slides show
exactly what the dashboard shows. Needs `pip install kaleido` (uses a local Chrome).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.io as pio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.analysis import patterns  # noqa: E402
from src.viz import figures as F  # noqa: E402

OUT = ROOT / "slides" / "figures"
# Slides use Fira Sans (Metropolis theme); 1 px here ~ 0.73 pt on the slide.
pio.templates["pulse"].layout.font.family = "Fira Sans"
pio.templates["pulse"].layout.font.size = 13


def save(fig, name, w, h, b=None):
    t = fig.layout.margin.t if fig.layout.margin.t is not None and fig.layout.margin.t > 12 else 12
    fig.update_layout(width=w, height=h, margin=dict(l=8, r=14, t=t, b=b if b is not None else (40 if fig.layout.xaxis.title.text else 8)))
    fig.write_image(OUT / f"{name}.pdf")
    print("wrote", name)


def cctv_examples(n_each: int = 1) -> None:
    """A few hand-labelled frames with the detector's boxes drawn on (validation images)."""
    import cv2
    lab = pd.read_csv(config.DATA / "validation" / "labels.csv")
    img_dir = config.DATA / "validation" / "images"
    picks = {"day": lab[lab["light"] == "day"].assign(t=lambda x: x.true_car + x.true_motorcycle)
             .sort_values("t", ascending=False).iloc[2],
             "night": lab[lab["light"] == "night"].iloc[0]}
    for light, r in picks.items():
        img = cv2.imread(str(img_dir / f"{r.frame_id}.jpg"))
        if img is None:
            continue
        det = config.INTERIM / "detections" / f"cam_{int(r.camera_id)}.parquet"
        if det.exists():
            d = pd.read_parquet(det)
            d = d[d["path"] == r.path] if "path" in d else d[d["frame_id"] == r.frame_id]
            h, w = img.shape[:2]
            for b in d.dropna(subset=["x1"]).itertuples():
                cv2.rectangle(img, (int(b.x1 * w), int(b.y1 * h)), (int(b.x2 * w), int(b.y2 * h)),
                              (214, 120, 42) if b.cls != "person" else (52, 104, 235), 2)  # BGR: blue vehicles, orange riders
        cv2.imwrite(str(OUT / f"cctv_{light}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("wrote cctv", light, r.path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    P = config.PROCESSED
    sw = pd.read_parquet(P / "slots_weather.parquet")
    ctx = pd.read_parquet(P / "camera_context.parquet")
    cl = pd.read_parquet(P / "camera_clusters.parquet")
    cen = pd.read_parquet(P / "cluster_centers.parquet")
    dp = pd.read_parquet(P / "direction_pairs.parquet")
    re_ = pd.read_parquet(P / "rain_effect.parquet")
    an = pd.read_parquet(P / "anomalies.parquet")
    pois = pd.read_parquet(config.EXTERNAL / "osm_pois.parquet")
    mr = pd.read_csv(config.REPORTS / "model_results.csv")

    import numpy as np
    ar = (ctx.latitude.max() - ctx.latitude.min() + .04) / np.cos(np.radians(ctx.latitude.mean())) / \
        (ctx.longitude.max() - ctx.longitude.min() + .04)
    save(F.camera_map_fig(ctx, cl, pois), "map", 360, int(360 * ar))
    save(F.profile_fig(patterns.city_profile(sw)), "rhythm", 600, 270)
    save(F.clusters_fig(cen, cl), "clusters", 300, 255)
    site = dp.loc[dp["camera_id"] == 225, "site_id"].iloc[0]
    save(F.direction_fig(dp[dp["site_id"] == site], highlight=225,
                        labels={225: "225 → Ratchayothin", 224: "224 → Lat Phrao"}), "direction", 300, 255)
    ww = patterns.weekday_weekend(sw)
    save(F.weekend_fig(ww, {176: "Chatuchak Park (weekend market) +25%",
                            395: "Sao Chingcha (Old Town) +14%"}), "weekend", 600, 260)
    save(F.rain_ci_fig(re_), "rain_ci", 330, 230)
    save(F.jams_scatter_fig(F.jams_per_day(sw, an)), "jams", 270, 230)
    save(F.models_fig(mr), "models", 600, 250, b=60)

    from src.de.validation import corrected_mix, evaluate
    fr = pd.read_parquet(config.INTERIM / "frames.parquet")
    fc = pd.read_parquet(config.INTERIM / "frame_counts.parquet")
    ev = evaluate(pd.read_csv(config.DATA / "validation" / "labels.csv"), fc, fr)
    save(F.detector_fig(ev), "detector", 330, 150)
    save(F.mix_fig(corrected_mix(fc, ev)), "mix", 330, 130)
    cctv_examples()


if __name__ == "__main__":
    main()
