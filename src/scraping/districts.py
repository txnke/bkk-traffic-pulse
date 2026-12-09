"""External source 3: which district each camera is in, and district statistics.

a) Nominatim reverse geocoding (OpenStreetMap, JSON API, max 1 request/s):
   coordinates -> district (khet) and sub-district (khwaeng).
b) Wikipedia "List of districts of Bangkok" scraped with requests +
   BeautifulSoup: population and number of sub-districts per district.
c) Data integration: district names are spelled differently in the two
   sources ('Khet Pathum Wan' vs 'Pathum Wan', 'Phaya Thai' vs 'Phayathai'),
   so names are normalised and fuzzy-matched; unmatched cameras fall back to
   the nearest district office coordinates from the same Wikipedia table.
"""
from __future__ import annotations

import difflib
import re

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from src.scraping.common import fetch
from src.utils import haversine_m, log

NOMINATIM = "https://nominatim.openstreetmap.org/reverse"
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_districts_of_Bangkok"


# ---------------------------------------------------------------- Nominatim
def parse_reverse(payload: dict) -> dict:
    a = payload.get("address", {})
    # Bangkok: khet (district) comes as "suburb", khwaeng (sub-district) as "quarter"
    district = a.get("city_district") or a.get("district") or a.get("borough") or a.get("suburb")
    sub = a.get("quarter") or a.get("neighbourhood")
    return {"district_osm": district, "subdistrict_osm": sub, "road_osm": a.get("road")}


def scrape_reverse(cams: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cam, lat, lon in cams[["camera_id", "latitude", "longitude"]].itertuples(index=False):
        p = fetch(NOMINATIM, params={"lat": lat, "lon": lon, "format": "jsonv2", "zoom": 14,
                                     "accept-language": "en", "addressdetails": 1}, sleep=1.1)
        rows.append({"camera_id": cam, **parse_reverse(p)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Wikipedia
def _num(text: str) -> float:
    text = re.sub(r"\[.*?\]", "", text)                  # footnotes like [1]
    text = re.sub(r"[^\d.\-]", "", text.replace(",", ""))
    return float(text) if text not in ("", "-", ".") else np.nan


def parse_wiki_districts(html: str) -> pd.DataFrame:
    """Find the wikitable whose header mentions District and Population."""
    soup = BeautifulSoup(html, "lxml")
    for table in soup.select("table.wikitable"):
        headers = [th.get_text(" ", strip=True) for th in table.select("tr th")]
        joined = " ".join(headers).lower().replace("- ", "")
        if "district" not in joined or "population" not in joined:
            continue
        first = table.select_one("tr")
        head = [c.get_text(" ", strip=True).lower().replace("- ", "")
                for c in first.find_all(["th", "td"])]   # 'Popu- lation' -> 'population'
        rows = []
        for tr in table.select("tr")[1:]:
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if len(cells) == len(head):
                rows.append(dict(zip(head, cells)))
        df = pd.DataFrame(rows)

        def col(key: str, conv=None):
            name = next((c for c in df.columns if key in c), None)
            if name is None:
                return np.nan
            return df[name].map(conv) if conv else df[name]

        out = pd.DataFrame({
            "district": col("district").str.replace(r"\[.*?\]", "", regex=True).str.strip(),
            "district_th": col("thai"),
            "population": col("population", _num),
            "n_subdistricts": col("subdistrict", _num),
            "district_lat": col("latitude", _num),
            "district_lon": col("longitude", _num),
        })
        log.info("Wikipedia: %d districts parsed", len(out))
        return out
    raise ValueError("district table not found - page layout changed?")


def scrape_wiki_districts() -> pd.DataFrame:
    return parse_wiki_districts(fetch(WIKI_URL, as_json=False))


def check_with_read_html(html: str) -> pd.DataFrame:
    """Cross-check of the BeautifulSoup parser with pandas.read_html."""
    from io import StringIO
    tables = pd.read_html(StringIO(html), match="Bang Kapi")   # header is "Popu-<br>lation"
    return tables[0]


# ---------------------------------------------------------------- matching
def norm(name) -> str:
    if not isinstance(name, str):
        return ""
    n = name.lower()
    n = re.sub(r"\b(khet|district|เขต)\b", "", n)
    return re.sub(r"[^a-z]", "", n)


def match_districts(rev: pd.DataFrame, wiki: pd.DataFrame, cams: pd.DataFrame) -> pd.DataFrame:
    keys = {norm(d): d for d in wiki["district"]}
    out = rev.copy()
    matched, method = [], []
    for d in out["district_osm"]:
        k = norm(d)
        hit = keys.get(k) or (difflib.get_close_matches(k, keys, n=1, cutoff=0.8) or [None])[0]
        hit = keys.get(hit, hit)
        matched.append(hit)
        method.append("exact" if norm(d) in keys else ("fuzzy" if hit else None))
    out["district"], out["district_match"] = matched, method
    # fallback: nearest district office (coarse, but better than missing)
    miss = out["district"].isna()
    if miss.any() and wiki["district_lat"].notna().any():
        c = cams.set_index("camera_id").loc[out.loc[miss, "camera_id"]]
        d = haversine_m(c["latitude"].to_numpy()[:, None], c["longitude"].to_numpy()[:, None],
                        wiki["district_lat"].to_numpy()[None, :], wiki["district_lon"].to_numpy()[None, :])
        out.loc[miss, "district"] = wiki["district"].to_numpy()[np.nanargmin(d, 1)]
        out.loc[miss, "district_match"] = "nearest_office"
    log.info("district matching: %s", out["district_match"].value_counts(dropna=False).to_dict())
    return out.merge(wiki, on="district", how="left")
