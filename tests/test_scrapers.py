"""Offline tests for the scraper parsers (no network needed): python -m pytest tests"""
import pandas as pd

from src.scraping import districts, osm, weather

WIKI_HTML = """<html><body><table class="wikitable sortable">
<tr><th>District (Khet)</th><th>Map Number</th><th>Postal code</th><th>Thai Name</th>
<th>Popu-<br/>lation</th><th>Number of Subdistricts (Khwaeng)</th><th>Latitude</th><th>Longitude</th></tr>
<tr><td>Pathum Wan</td><td>7</td><td>10330</td><td>ปทุมวัน</td><td>45,256</td><td>4</td><td>13.744942</td><td>100.5222</td></tr>
<tr><td>Phaya Thai</td><td>14</td><td>10400</td><td>พญาไท</td><td>67,184[2]</td><td>2</td><td>13.78</td><td>100.542</td></tr>
<tr><td>Chatuchak</td><td>30</td><td>10900</td><td>จตุจักร</td><td>153,232</td><td>5</td><td>13.828</td><td>100.56</td></tr>
</table></body></html>"""


def test_wiki_parser():
    df = districts.parse_wiki_districts(WIKI_HTML)
    assert list(df["district"]) == ["Pathum Wan", "Phaya Thai", "Chatuchak"]
    assert df.loc[1, "population"] == 67184            # comma + footnote removed
    assert df.loc[0, "n_subdistricts"] == 4
    assert abs(df.loc[2, "district_lat"] - 13.828) < 1e-9


def test_district_matching():
    wiki = districts.parse_wiki_districts(WIKI_HTML)
    # spelling variants: 'Khet ' prefix, missing space, a typo, and no answer at all
    rev = pd.DataFrame({"camera_id": [1, 2, 3, 4],
                        "district_osm": ["Khet Pathum Wan", "Phayathai", "Chathuchak", None]})
    cams = pd.DataFrame({"camera_id": [1, 2, 3, 4], "latitude": [13.74, 13.78, 13.83, 13.781],
                         "longitude": [100.52, 100.54, 100.561, 100.543]})
    out = districts.match_districts(rev, wiki, cams)
    assert list(out["district"]) == ["Pathum Wan", "Phaya Thai", "Chatuchak", "Phaya Thai"]
    assert list(out["district_match"]) == ["exact", "exact", "fuzzy", "nearest_office"]


def test_open_meteo_multi_location():
    cams = pd.DataFrame({"camera_id": [1, 2], "latitude": [13.70, 13.80], "longitude": [100.50, 100.60]})
    grid = weather.camera_grid(cams)
    payload = [{"hourly": {"time": ["2026-08-25T00:00", "2026-08-25T01:00"], "precipitation": [0, 1.2]}},
               {"hourly": {"time": ["2026-08-25T00:00", "2026-08-25T01:00"], "precipitation": [0, 0]}}]
    df = weather._to_frame(payload, grid)
    assert len(df) == 4 and df["grid_id"].nunique() == 2
    single = weather._to_frame(payload[0], grid.iloc[:1])
    assert len(single) == 2


def test_overpass_parsing():
    payload = {"elements": [
        {"type": "node", "id": 1, "lat": 13.7, "lon": 100.5, "tags": {"amenity": "school", "name": "A"}},
        {"type": "way", "id": 2, "center": {"lat": 13.71, "lon": 100.51}, "tags": {"shop": "mall"}},
        {"type": "node", "id": 3, "lat": 13.7, "lon": 100.5, "tags": {"amenity": "bench"}}]}
    pois = osm.parse_elements(payload)
    assert list(pois["poi_type"]) == ["school", "mall_market"]
    road = osm.parse_road({"elements": [{"tags": {"highway": "residential"}},
                                        {"tags": {"highway": "primary", "lanes": "4", "maxspeed": "60",
                                                  "name": "ถนนพหลโยธิน", "name:en": "Phahon Yothin Road"}}]})
    assert road["road_class"] == "primary" and road["lanes"] == 4 and road["road_name"] == "Phahon Yothin Road"


def test_poi_features():
    cams = pd.DataFrame({"camera_id": [1], "latitude": [13.7], "longitude": [100.5]})
    pois = pd.DataFrame({"poi_type": ["school", "school"], "lat": [13.7009, 13.72], "lon": [100.5, 100.5]})
    f = osm.poi_features(cams, pois)
    assert f.loc[0, "n_school_300m"] == 1 and f.loc[0, "n_school_1000m"] == 1
    assert 90 < f.loc[0, "dist_school_m"] < 110
