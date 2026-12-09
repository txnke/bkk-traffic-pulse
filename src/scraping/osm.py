"""External source 2: OpenStreetMap via the Overpass API (land use around cameras).

Two kinds of queries:
1. One bounding-box query for points of interest that generate traffic
   (schools, hospitals, malls, markets, rail stations, bus stops, signals ...).
   Distances to every camera are then computed locally -> counts within
   300 / 500 / 1000 m and distance to the nearest BTS/MRT/rail station.
2. One small 'around' query per camera for the road it watches:
   road class (trunk/primary/...), number of lanes, speed limit, one-way, name.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.scraping.common import fetch
from src.utils import haversine_m, log

OVERPASS = "https://overpass-api.de/api/interpreter"
# public mirrors with the same data: the main server returned 502 / timeouts on 25 Nov 2026
MIRRORS = [OVERPASS, "https://overpass.private.coffee/api/interpreter",
           "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
           "https://overpass.kumi.systems/api/interpreter"]


def overpass(query: str, sleep: float = 1.0) -> dict:
    """Ask the Overpass servers in turn until one answers."""
    for url in MIRRORS:
        try:
            return fetch(url, data=query, sleep=sleep, retries=2, timeout=90)
        except RuntimeError:
            log.warning("Overpass server busy: %s", url)
    raise RuntimeError("all Overpass servers busy - try again later")
ROAD_RANK = {"motorway": 1, "trunk": 2, "primary": 3, "secondary": 4, "tertiary": 5,
             "unclassified": 6, "residential": 6, "living_street": 7, "service": 7}


def poi_type(tags: dict) -> str | None:
    a, sh, rw = tags.get("amenity"), tags.get("shop"), tags.get("railway")
    if a in ("school", "kindergarten", "college", "university"):
        return "school"
    if a in ("hospital", "clinic"):
        return "hospital"
    if sh == "mall" or a == "marketplace" or sh == "department_store":
        return "mall_market"
    if rw == "station" or tags.get("public_transport") == "station":
        return "rail_station"
    if a == "place_of_worship":
        return "temple"
    if tags.get("tourism") in ("attraction", "hotel"):
        return "tourism"
    if tags.get("highway") == "bus_stop":
        return "bus_stop"
    if tags.get("highway") == "traffic_signals":
        return "traffic_signal"
    return None


def poi_query(s, w, n, e) -> str:
    bb = f"({s},{w},{n},{e})"
    return f"""[out:json][timeout:180];
(
  nwr["amenity"~"^(school|kindergarten|college|university|hospital|clinic|marketplace|place_of_worship)$"]{bb};
  nwr["shop"~"^(mall|department_store)$"]{bb};
  nwr["railway"="station"]{bb};
  nwr["public_transport"="station"]{bb};
  nwr["tourism"~"^(attraction|hotel)$"]{bb};
  node["highway"~"^(bus_stop|traffic_signals)$"]{bb};
);
out center tags;"""


def parse_elements(payload: dict) -> pd.DataFrame:
    rows = []
    for el in payload.get("elements", []):
        tags = el.get("tags", {})
        lat = el.get("lat", el.get("center", {}).get("lat"))
        lon = el.get("lon", el.get("center", {}).get("lon"))
        t = poi_type(tags)
        if t and lat is not None:
            rows.append({"osm_id": f"{el['type']}/{el['id']}", "poi_type": t, "lat": lat, "lon": lon,
                         "name": tags.get("name:en", tags.get("name"))})
    return pd.DataFrame(rows).drop_duplicates("osm_id")


def scrape_pois(cams: pd.DataFrame, margin: float = 0.015) -> pd.DataFrame:
    s, n = cams["latitude"].min() - margin, cams["latitude"].max() + margin
    w, e = cams["longitude"].min() - margin, cams["longitude"].max() + margin
    pois = parse_elements(overpass(poi_query(s, w, n, e), sleep=2))
    log.info("OSM POIs: %s", pois["poi_type"].value_counts().to_dict())
    return pois


def poi_features(cams: pd.DataFrame, pois: pd.DataFrame) -> pd.DataFrame:
    out = cams[["camera_id"]].copy()
    d = haversine_m(cams["latitude"].to_numpy()[:, None], cams["longitude"].to_numpy()[:, None],
                    pois["lat"].to_numpy()[None, :], pois["lon"].to_numpy()[None, :])
    for t in sorted(pois["poi_type"].unique()):
        cols = (pois["poi_type"] == t).to_numpy()
        for r in config.POI_RADII_M:
            out[f"n_{t}_{r}m"] = (d[:, cols] <= r).sum(1)
        out[f"dist_{t}_m"] = d[:, cols].min(1).round()
    return out


def road_query(lat: float, lon: float, radius: int = 40) -> str:
    return f'[out:json][timeout:60];way(around:{radius},{lat},{lon})["highway"];out tags;'


def parse_road(payload: dict) -> dict:
    """Pick the most important road near the camera."""
    best = None
    for el in payload.get("elements", []):
        t = el.get("tags", {})
        rank = ROAD_RANK.get(t.get("highway", "").replace("_link", ""), 9)
        if best is None or rank < best[0]:
            best = (rank, t)
    if best is None:
        return {"road_class": None}
    rank, t = best
    lanes = pd.to_numeric(str(t.get("lanes", "")).split(";")[0], errors="coerce")
    speed = pd.to_numeric(str(t.get("maxspeed", "")).split(" ")[0], errors="coerce")
    return {"road_class": t.get("highway", "").replace("_link", ""), "road_rank": rank,
            "lanes": lanes, "maxspeed": speed, "oneway": t.get("oneway") == "yes",
            "on_bridge": t.get("bridge") == "yes",
            "road_name": t.get("name:en", t.get("name"))}


def scrape_roads(cams: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cam, lat, lon in cams[["camera_id", "latitude", "longitude"]].itertuples(index=False):
        try:
            rows.append({"camera_id": cam, **parse_road(overpass(road_query(lat, lon)))})
        except RuntimeError:                     # keep going: road details are optional
            rows.append({"camera_id": cam, "road_class": None})
    roads = pd.DataFrame(rows)
    log.info("OSM roads: %s", roads["road_class"].value_counts(dropna=False).to_dict())
    return roads
