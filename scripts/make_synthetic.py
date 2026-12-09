"""Generate a SYNTHETIC demo dataset with the exact schema of the real pipeline.

Purpose: develop and test the analysis, models and dashboard before the real
detection run is finished. Nothing produced from this data is a finding.
A marker file data/SYNTHETIC_DEMO makes the dashboard show a warning banner;
`python -m src.pipeline inventory ...` on the real zip removes it.

    python scripts/make_synthetic.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.de.metadata import clean_metadata  # noqa: E402
from src.utils import light_condition, solar_elevation, write_pq  # noqa: E402

rng = np.random.default_rng(7)
START, END = pd.Timestamp("2026-08-25 06:10"), pd.Timestamp("2026-08-31 21:50")
TYPES = {"inbound": [(7.5, 1.4, 1.0), (17.5, 2, .45)], "outbound": [(8, 1.5, .45), (18, 1.8, 1.0)],
         "commuter": [(8, 1.3, .9), (17.8, 1.6, 1.0)], "commercial": [(12.5, 3.5, 1.0), (19, 2, .5)],
         "allday": [(10, 5, .8), (18, 4, .8)]}


def profile(hour: np.ndarray, kind: str, weekend: np.ndarray) -> np.ndarray:
    base = 0.08 + 0.12 * ((hour > 6) & (hour < 23))
    for mu, sd, a in TYPES[kind]:
        amp = np.where(weekend & (mu < 10), a * 0.45, a)
        mu_eff = np.where(weekend, mu + 1.5, mu)
        base = base + amp * np.exp(-0.5 * ((hour - mu_eff) / sd) ** 2)
    return base


def main() -> None:
    config.ensure_dirs()
    raw = pd.read_csv(config.CCTV_INFO)
    cams, audit = clean_metadata(raw)          # metadata cleaning is real, not synthetic
    write_pq(cams, config.PROCESSED / "cameras_clean.parquet")
    audit.to_csv(config.REPORTS / "metadata_audit.csv", index=False)
    times = pd.date_range(START, END, freq="10min")
    times = times[(times.hour >= 6) & (times.hour < 22)]        # like the real data: 06:00-22:00

    # rain: three afternoon storms + a night shower (hourly, synthetic)
    hours = pd.date_range(START.floor("D"), END.ceil("D"), freq="h")
    precip = np.zeros(len(hours))
    for day, h0, dur, mm in [(26, 16, 3, 9), (28, 15, 2, 14), (30, 17, 4, 6), (29, 2, 2, 3)]:
        m = (hours.day == day) & (hours.hour >= h0) & (hours.hour < h0 + dur)
        precip[m] = mm * rng.uniform(0.5, 1.2, m.sum())
    rain_hour = pd.Series(precip, index=hours)

    frames, counts = [], []
    fid = 0
    for _, c in cams.iterrows():
        kind = rng.choice(list(TYPES), p=[.22, .22, .3, .16, .1])
        scale = rng.lognormal(2.2, 0.5)
        moto = rng.uniform(0.25, 0.6)
        t = times[rng.random(len(times)) > 0.01]                 # ~1% missing images
        hour = (t.hour + t.minute / 60).to_numpy()
        we = np.asarray(t.dayofweek >= 5)
        rain = rain_hour.reindex(t.floor("h")).to_numpy() >= config.RAIN_MM
        elev = solar_elevation(pd.Series(t), c["latitude"], c["longitude"])
        light = light_condition(elev)
        lam = scale * profile(hour, kind, we) * np.where(rain, 0.9, 1.0)
        recall = np.where(light == "night", 0.75, 1.0)            # detector misses at night
        n_car = rng.poisson(lam * (1 - moto) * recall)
        n_moto = rng.poisson(lam * moto * np.where(rain, 0.6, 1.0) * recall)
        n_bus = rng.poisson(0.05 * lam)
        n_truck = rng.poisson(0.06 * lam * np.where((hour < 5) | (hour > 22), 2, 1))
        occ = np.clip((n_car + 0.4 * n_moto + 2 * n_bus + 2 * n_truck) / (scale * 2.2)
                      * np.where(rain, 1.25, 1.0) + rng.normal(0, .02, len(t)), 0, 1)
        n = len(t)
        brightness = np.where(light == "day", rng.normal(130, 15, n),
                              np.where(light == "twilight", rng.normal(90, 15, n), rng.normal(55, 12, n)))
        valid = rng.random(n) > 0.015
        frozen = ~valid & (rng.random(n) > 0.5)
        ids = np.arange(fid, fid + n)
        fid += n
        frames.append(pd.DataFrame({
            "frame_id": ids, "path": [f"cctv_images/{c.camera_id}/{x:%Y%m%d_%H%M%S}.jpg" for x in t],
            "camera_id": c.camera_id, "ts": t, "ts_source": "filename", "file_bytes": 40000,
            "slot_ts": t, "readable": True, "width": 352, "height": 288,
            "brightness": brightness, "contrast": rng.normal(45, 8, n), "sharpness": rng.lognormal(7, .5, n),
            "glare_frac": np.where(light == "night", rng.uniform(.01, .05, n), .002),
            "colorfulness": np.where(light == "night", 8, 30) + rng.normal(0, 3, n),
            "is_blank": ~valid & ~frozen, "is_frozen": frozen, "is_placeholder": False,
            "is_view_shift": False, "sun_elev": elev, "light": light, "valid": valid,
            "camera_type_truth": kind}))
        counts.append(pd.DataFrame({
            "frame_id": ids[valid], "camera_id": c.camera_id, "n_car": n_car[valid],
            "n_motorcycle": n_moto[valid], "n_bus": n_bus[valid], "n_truck": n_truck[valid],
            "n_bicycle": rng.poisson(.05, valid.sum()), "n_pedestrian": rng.poisson(1, valid.sum()),
            "n_static": rng.poisson(.3, valid.sum()), "n_person_as_moto": rng.poisson(.4, valid.sum()),
            "occupancy": occ[valid]}))
    fr = pd.concat(frames, ignore_index=True)
    fc = pd.concat(counts, ignore_index=True)
    fc["n_vehicle"] = fc[["n_car", "n_motorcycle", "n_bus", "n_truck", "n_bicycle"]].sum(1)
    fc["pcu"] = sum(fc[f"n_{k}"] * v for k, v in config.PCU.items())
    write_pq(fr, config.INTERIM / "frames.parquet")
    from src.pipeline import _report
    _report({"inventory": {"files_total": len(fr) + 40, "files_clean": len(fr)},
             "quality": {"frames": len(fr), "valid": int(fr["valid"].sum()), "unreadable": 0,
                         "blank": int(fr["is_blank"].sum()), "frozen": int(fr["is_frozen"].sum()),
                         "placeholder": 0, "view_shift": 0},
             "detection": {"parked_boxes_removed": int(fc["n_static"].sum()),
                           "persons_counted_as_motorcycle": int(fc["n_person_as_moto"].sum())}})
    write_pq(fc, config.INTERIM / "frame_counts.parquet")

    # ---- synthetic external data (same schema as the scrapers produce)
    from src.scraping.weather import camera_grid
    grid = camera_grid(cams)
    wx = pd.concat([pd.DataFrame({
        "time": hours, "grid_id": g, "precipitation": precip * rng.uniform(.6, 1.4),
        "rain": precip, "temperature_2m": 29 + 3 * np.sin((hours.hour - 9) / 24 * 2 * np.pi)
        - 0.3 * precip, "relative_humidity_2m": 70 + 2 * precip, "cloud_cover": np.clip(40 + 8 * precip, 0, 100),
        "wind_speed_10m": rng.uniform(3, 12, len(hours)), "weather_code": np.where(precip > .5, 61, 2),
        "pm2_5": rng.normal(18, 4, len(hours)), "pm10": rng.normal(30, 6, len(hours)),
        "nitrogen_dioxide": rng.normal(25, 6, len(hours)), "carbon_monoxide": rng.normal(300, 40, len(hours))})
        for g in grid["grid_id"].unique()], ignore_index=True)
    wx["is_raining"] = wx["precipitation"] >= config.RAIN_MM
    write_pq(wx, config.EXTERNAL / "weather_hourly.parquet")
    write_pq(grid, config.EXTERNAL / "camera_weather_grid.parquet")

    types = ["school", "hospital", "mall_market", "rail_station", "temple", "bus_stop", "traffic_signal"]
    n_poi = 3000
    pois = pd.DataFrame({"osm_id": [f"node/{i}" for i in range(n_poi)],
                         "poi_type": rng.choice(types, n_poi, p=[.12, .05, .06, .03, .08, .4, .26]),
                         "lat": rng.uniform(cams.latitude.min() - .01, cams.latitude.max() + .01, n_poi),
                         "lon": rng.uniform(cams.longitude.min() - .01, cams.longitude.max() + .01, n_poi),
                         "name": None})
    roads = pd.DataFrame({"camera_id": cams["camera_id"],
                          "road_class": rng.choice(["trunk", "primary", "secondary", "tertiary"], len(cams),
                                                   p=[.2, .45, .25, .1]),
                          "lanes": rng.choice([2, 3, 4, 6], len(cams)), "maxspeed": rng.choice([50, 60, 80], len(cams)),
                          "oneway": rng.random(len(cams)) > .6, "on_bridge": False,
                          "road_name": None})
    roads["road_rank"] = roads["road_class"].map({"trunk": 2, "primary": 3, "secondary": 4, "tertiary": 5})
    districts = cams[["camera_id"]].assign(
        district_osm="Demo", subdistrict_osm=None, road_osm=None, district=rng.choice(
            ["Pathum Wan", "Chatuchak", "Huai Khwang", "Bang Rak", "Phaya Thai"], len(cams)),
        district_match="synthetic")
    districts["population"] = districts["district"].map(
        {"Pathum Wan": 46000, "Chatuchak": 155000, "Huai Khwang": 75000, "Bang Rak": 40000, "Phaya Thai": 68000})
    write_pq(pois, config.EXTERNAL / "osm_pois.parquet")
    write_pq(roads, config.EXTERNAL / "osm_roads.parquet")

    from src.pipeline import build_context
    build_context(cams, pois, roads, districts)
    (config.DATA / "SYNTHETIC_DEMO").write_text("synthetic demo data - not real results\n")
    from src.pipeline import stage_aggregate, stage_analyze, stage_join, stage_train
    stage_aggregate()
    stage_join()
    stage_analyze()
    stage_train(quick=True)
    print("synthetic demo data written to", config.DATA)


if __name__ == "__main__":
    main()
