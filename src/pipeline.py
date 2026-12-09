"""Run the whole workflow stage by stage.

    python -m src.pipeline inventory quality detect counts   # heavy, Colab GPU
    python -m src.pipeline aggregate scrape analyze train    # light
    python -m src.pipeline all

Each stage reads the previous stage's files from data/ and writes its own,
so stages can run on different machines and be re-run independently.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src import config
from src.utils import log, read_pq, write_pq

P = config.PROCESSED
I = config.INTERIM
E = config.EXTERNAL
REPORT = config.REPORTS / "pipeline_report.json"


def _report(update: dict) -> None:
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    rep = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    rep.update(update)
    REPORT.write_text(json.dumps(rep, indent=2, default=str))


def migrate_detections() -> int:
    """Older runs keyed detections only by frame_id. Add the image path, so
    detections survive a re-built inventory (frame ids may change)."""
    det_dir, inv_file = I / "detections", I / "inventory.parquet"
    if not det_dir.exists() or not inv_file.exists():
        return 0
    inv = read_pq(inv_file)
    paths = inv.set_index("frame_id")["path"]
    n = 0
    for f in sorted(det_dir.glob("cam_*.parquet")):
        d = pd.read_parquet(f)
        if "path" not in d.columns:
            d["path"] = d["frame_id"].map(paths)
            d.to_parquet(f, index=False)
            cam = int(f.stem.split("_")[1])
            # every image of the old inventory was processed, also those with 0 boxes
            f.with_suffix(".done.txt").write_text(
                "\n".join(inv.loc[inv["camera_id"] == cam, "path"]), encoding="utf-8")
            n += 1
    if n:
        log.info("added image paths to %d old detection files", n)
    return n


def stage_inventory() -> None:
    from src.de.inventory import build_inventory, clean_inventory, default_source
    from src.de.metadata import clean_metadata
    (config.DATA / "SYNTHETIC_DEMO").unlink(missing_ok=True)   # real data from here on
    migrate_detections()                      # must happen before the old inventory is replaced
    raw = pd.read_csv(config.CCTV_INFO)
    cams, audit = clean_metadata(raw)
    write_pq(cams, P / "cameras_clean.parquet")
    audit.to_csv(config.REPORTS / "metadata_audit.csv", index=False)
    src = default_source()
    inv, rep = clean_inventory(build_inventory(src, set(cams["camera_id"])), cams)
    write_pq(inv, I / "inventory.parquet")
    _report({"inventory": rep, "metadata": {"cameras": len(cams),
                                            "values_fixed": len(audit),
                                            "names_from_thai": int(cams["name_missing"].sum())}})


def stage_quality(workers: int = 4) -> None:
    from src.de.inventory import check_timezone, default_source
    from src.de.quality import compute_quality, flag_frames
    inv, cams = read_pq(I / "inventory.parquet"), read_pq(P / "cameras_clean.parquet")
    old = I / "frames.parquet"
    reuse = read_pq(old) if old.exists() else None       # metrics of images already measured
    fr = compute_quality(inv, default_source().path, workers, reuse=reuse)
    brightness_by_hour = check_timezone(fr[fr["readable"]])
    fr = flag_frames(fr, cams)
    write_pq(fr, I / "frames.parquet")
    _report({"quality": {"frames": len(fr), "valid": int(fr["valid"].sum()),
                         "unreadable": int((~fr["readable"]).sum()),
                         "blank": int(fr["is_blank"].sum()), "frozen": int(fr["is_frozen"].sum()),
                         "placeholder": int(fr["is_placeholder"].sum()),
                         "view_shift": int(fr["is_view_shift"].sum()), "tz_shift_h": 0,
                         "hours_covered": f"{fr['ts'].dt.hour.min():02d}:00-{fr['ts'].dt.hour.max():02d}:59",
                         "brightness_by_hour": brightness_by_hour,
                         "light": fr["light"].value_counts().to_dict()}})


def stage_detect() -> None:
    from src.de.detect import run_detection
    from src.de.inventory import default_source
    run_detection(read_pq(I / "frames.parquet"), default_source())


def stage_counts() -> None:
    from src.de.detect import load_detections
    from src.de.vehicles import frame_counts
    fr = read_pq(I / "frames.parquet")
    fc, masks = frame_counts(load_detections(frames=fr), fr)
    write_pq(fc, I / "frame_counts.parquet")
    np.savez_compressed(I / "road_masks.npz", **{str(k): v for k, v in masks.items()})
    _report({"detection": {"frames_with_counts": len(fc), "vehicles": int(fc["n_vehicle"].sum()),
                           "parked_boxes_removed": int(fc["n_static"].sum()),
                           "persons_counted_as_motorcycle": int(fc["n_person_as_moto"].sum())}})


def stage_scrape() -> None:
    from src.scraping.districts import match_districts, scrape_reverse, scrape_wiki_districts
    from src.scraping.osm import poi_features, scrape_pois, scrape_roads
    from src.scraping.weather import scrape_weather
    cams = read_pq(P / "cameras_clean.parquet")
    fr = read_pq(I / "frames.parquet")
    start, end = fr["ts"].min().date().isoformat(), fr["ts"].max().date().isoformat()

    hourly, grid = scrape_weather(cams, start, end)
    write_pq(hourly, E / "weather_hourly.parquet")
    write_pq(grid, E / "camera_weather_grid.parquet")
    pois = scrape_pois(cams)
    write_pq(pois, E / "osm_pois.parquet")
    roads = scrape_roads(cams)
    write_pq(roads, E / "osm_roads.parquet")
    wiki = scrape_wiki_districts()
    write_pq(wiki, E / "wiki_districts.parquet")
    rev = scrape_reverse(cams)
    write_pq(rev, E / "nominatim_reverse.parquet")
    build_context(cams, pois, roads, match_districts(rev, wiki, cams))
    if (P / "slots.parquet").exists():
        stage_join()


def build_context(cams, pois, roads, districts) -> pd.DataFrame:
    from src.scraping.osm import poi_features
    ctx = (cams.merge(poi_features(cams, pois), on="camera_id", how="left")
           .merge(roads, on="camera_id", how="left")
           .merge(districts.drop(columns=[c for c in ["latitude", "longitude"] if c in districts]),
                  on="camera_id", how="left"))
    # integration bonus: cameras without an English name get the OSM road name
    fill = ctx["name_missing"] & ctx["road_name"].notna()
    if fill.any():
        ctx.loc[fill, "name"] = (ctx.loc[fill, "road_name"].astype(str) + " ("
                                 + ctx.loc[fill, "location_th"].astype(str) + ")")
    ctx["label"] = ctx["camera_id"].astype(str) + " · " + ctx["name"].str.slice(0, 45)
    write_pq(ctx, P / "camera_context.parquet")
    _report({"external": {"pois": len(pois), "roads_found": int(roads["road_class"].notna().sum()),
                          "districts_matched": int(ctx["district"].notna().sum()),
                          "names_filled_from_osm": int(fill.sum())}})
    return ctx


def stage_aggregate() -> None:
    """frames + counts -> camera x 10-min table (needs no scraped data)."""
    from src.de.aggregate import build_slots
    fr, fc = read_pq(I / "frames.parquet"), read_pq(I / "frame_counts.parquet")
    cams = read_pq(P / "cameras_clean.parquet")
    slots = build_slots(fr, fc, cams)
    write_pq(slots, P / "slots.parquet")
    _report({"slots": {"rows": len(slots),
                       "imputation": slots["imputation"].value_counts().to_dict(),
                       "frame_status": slots["frame_status"].value_counts().to_dict()}})


def stage_join() -> None:
    """slots + hourly weather -> slots_weather (runs automatically after scrape)."""
    from src.analysis.weather_effect import attach_weather
    sw = attach_weather(read_pq(P / "slots.parquet"), read_pq(E / "weather_hourly.parquet"),
                        read_pq(E / "camera_weather_grid.parquet"))
    write_pq(sw, P / "slots_weather.parquet")


def stage_analyze() -> None:
    from src.analysis import anomalies, clustering, patterns, weather_effect
    sw = read_pq(P / "slots_weather.parquet")
    cams = read_pq(P / "camera_context.parquet")
    cl = clustering.cluster_cameras(sw)
    write_pq(cl["assign"], P / "camera_clusters.parquet")
    write_pq(cl["centers"], P / "cluster_centers.parquet")
    write_pq(patterns.peak_hours(sw), P / "peak_hours.parquet")
    write_pq(patterns.direction_pairs(sw, cams), P / "direction_pairs.parquet")
    write_pq(anomalies.find_anomalies(sw), P / "anomalies.parquet")
    rain = weather_effect.rain_effect(sw)
    write_pq(rain, P / "rain_effect.parquet")
    _report({"insights": {**patterns.summary_numbers(sw), "k_clusters": cl["k"],
                          "silhouette": cl["silhouette"],
                          "cluster_sizes": cl["assign"]["cluster"].value_counts().to_dict(),
                          "rain_effect": rain.to_dict("records")}})


def stage_train(quick: bool = False, sample: int | None = None) -> None:
    from src.ml.features import make_ml_df, split_days
    from src.ml.train import train_all
    sw = read_pq(P / "slots_weather.parquet")
    ctx = read_pq(P / "camera_context.parquet")
    ctx_cols = ["camera_id"] + [c for c in ctx.columns if c.startswith(("n_", "dist_"))] + \
        ["road_class", "lanes", "maxspeed", "oneway", "population", "cams_at_site"]
    train_days, test_days = split_days(sw)
    ml, stats = make_ml_df(sw, ctx[[c for c in ctx_cols if c in ctx]], train_days)
    write_pq(ml, P / "ml_df.parquet")
    write_pq(stats, P / "camera_thresholds.parquet")
    res = train_all(ml, quick=quick, sample=sample)
    _report({"model": {"train_days": train_days, "test_days": test_days,
                       "results": res.round(3).to_dict("records")}})


STAGES = {"inventory": stage_inventory, "quality": stage_quality, "detect": stage_detect,
          "counts": stage_counts, "aggregate": stage_aggregate, "scrape": stage_scrape,
          "join": stage_join, "analyze": stage_analyze, "train": stage_train}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=list(STAGES) + ["all"])
    ap.add_argument("--quick", action="store_true", help="small grids for a fast test run")
    args = ap.parse_args()
    config.ensure_dirs()
    todo = [s for s in STAGES if s != "join"] if "all" in args.stages else args.stages
    for st in todo:
        log.info("===== stage: %s =====", st)
        STAGES[st](quick=args.quick) if st == "train" else STAGES[st]()


if __name__ == "__main__":
    main()
