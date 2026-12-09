"""Clean the camera metadata (cctv_info.csv).

Problems found by inspecting the file (see notebook 01):
- placeholder English names: 'connect BMAcctv' (4 cameras) and '0'
- missing English names / directions (NaN)
- Google-Translate debris: '17/5000 Ratchada-Ratchaphruek Intersection'
- double spaces, typos ('Juncion'), duplicated words ('Intersection Intersection')
- the Thai name sometimes starts with an internal camera code ('TF-KS-01-...')
- several cameras share one physical site but look in different directions
- ip_address is an identifier with no analytical value -> dropped
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.utils import haversine_m, log

PLACEHOLDERS = {"connect bmacctv", "0", "", "nan", "none"}
# cameras without any English name in the source data: romanised by us from the Thai name
MANUAL_EN = {915: "Wongwian Yai Roundabout", 1589: "Maen Si Intersection",
             939: "Mahatthai Intersection", 913: "S.A.B. Intersection",
             938: "Ramkhamhaeng - Rama 9 Intersection"}
CODE = re.compile(r"^(?P<code>[A-Za-z][A-Za-z0-9-]*?)-(?=[฀-๿])")  # ASCII code before Thai text
FROM_TO = re.compile(r"(?:from\s+(?P<frm>.+?))?\s*(?:towards?\s+(?P<to>.+))?$", re.I)


def _clean_text(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    s = s.str.replace(r"^\d+/5000\s*", "", regex=True)          # translator debris
    s = s.str.replace(r"\s+", " ", regex=True)
    s = s.str.replace(r"\b(\w+) \1\b", r"\1", regex=True)        # 'Intersection Intersection'
    s = s.str.replace("Juncion", "Junction", regex=False)
    s = s.str.replace(r"\s*,\s*", ", ", regex=True)
    return s.mask(s.str.lower().isin(PLACEHOLDERS))


def parse_direction(detail: pd.Series) -> pd.DataFrame:
    """'From A towards B' -> from_place=A, to_place=B (either may be missing)."""
    out = detail.fillna("").str.replace(r"^(the car comes |the front of the car is coming )",
                                        "", case=False, regex=True)
    ext = out.str.extract(FROM_TO)
    for c in ext:
        ext[c] = ext[c].str.strip(" .").replace("", np.nan)
    return ext.rename(columns={"frm": "from_place", "to": "to_place"})


def assign_sites(df: pd.DataFrame, radius_m: float = 60) -> pd.Series:
    """Group cameras closer than radius_m into one physical site (single linkage)."""
    lat, lon = df["latitude"].to_numpy(), df["longitude"].to_numpy()
    d = haversine_m(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    n = len(df)
    site = np.arange(n)
    for i in range(n):                                  # tiny n=100: simple union-find
        for j in np.where(d[i] < radius_m)[0]:
            a, b = site[i], site[j]
            if a != b:
                site[site == max(a, b)] = min(a, b)
    return pd.Series(pd.factorize(site)[0], index=df.index)


def clean_metadata(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean camera table, before/after audit table for the report)."""
    df = raw.copy()
    audit = []
    for col in ["location_en", "location_detail_en"]:
        before = df[col].copy()
        df[col] = _clean_text(df[col])
        changed = before.astype("string").fillna("<NA>") != df[col].fillna("<NA>")
        audit += [{"camera_id": c, "column": col, "before": b, "after": a}
                  for c, b, a in zip(df.loc[changed, "camera_id"], before[changed], df.loc[changed, col])]

    code = df["location"].str.extract(CODE)["code"]
    df["cam_code"] = code
    df["location_th"] = df["location"].str.replace(CODE, "", regex=True).str.replace("-", " ").str.strip()
    df["detail_th"] = df["location_detail"].str.replace("-", " ").str.strip()
    df = pd.concat([df, parse_direction(df["location_detail_en"])], axis=1)

    df["name_missing"] = df["location_en"].isna()
    df["site_id"] = assign_sites(df)
    df["cams_at_site"] = df.groupby("site_id")["camera_id"].transform("size")
    # display name: English if available, otherwise the cleaned Thai name
    manual = df["camera_id"].map(MANUAL_EN)
    df["name_source"] = np.select([df["location_en"].notna(), manual.notna()],
                                  ["cctv_info", "romanised from Thai"], "Thai only")
    df["name"] = df["location_en"].fillna(manual).fillna(df["location_th"])
    df["label"] = df["camera_id"].astype(str) + " · " + df["name"].str.slice(0, 45)

    df = df.drop(columns=["ip_address", "location", "location_detail"])
    log.info("metadata: %d cameras, %d names imputed from Thai, %d multi-camera sites",
             len(df), int(df["name_missing"].sum()), int((df.groupby('site_id').size() > 1).sum()))
    return df, pd.DataFrame(audit)
