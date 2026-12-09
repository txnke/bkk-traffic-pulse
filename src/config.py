"""Central configuration: paths, constants and tunable thresholds.

Every stage of the pipeline reads its settings from here so the whole project
can be re-run with different choices (e.g. another YOLO model) in one place.
Set the environment variable BKK_DATA_DIR to keep data outside the repo
(e.g. on Google Drive when running in Colab).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("BKK_DATA_DIR", ROOT / "data"))

RAW = DATA / "raw"              # untouched inputs (zip, cctv_info.csv)
INTERIM = DATA / "interim"      # machine outputs (inventory, quality, detections)
EXTERNAL = DATA / "external"    # scraped / API data
PROCESSED = DATA / "processed"  # cleaned, analysis-ready tables
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

CCTV_INFO = RAW / "cctv_info.csv"
# Either the original zip or an extracted folder works; the zip is read directly.
# In Colab the zip is copied to the fast local disk: BKK_IMAGES_ZIP=/content/cctv_images.zip
IMAGES_ZIP = Path(os.environ.get("BKK_IMAGES_ZIP", RAW / "cctv_images.zip"))
IMAGES_DIR = RAW / "cctv_images"

# Google Drive file ids of the course dataset (shared by the lecturer)
GDRIVE_ZIP_ID = "1mHP-N0qtbBy5IxhjZVovP_8g1Hw2H7dO"
GDRIVE_INFO_ID = "1VSCzWeNOV7ds_d9BNJ9i20_9JzyncL2F"

TZ = "Asia/Bangkok"
SLOT = "10min"                  # images arrive every ~10 minutes, 06:10-22:00 daily
SLOT_MIN = 10

# ---------------------------------------------------------------- detection
YOLO_WEIGHTS = os.environ.get("BKK_YOLO", "yolo11s.pt")
YOLO_IMGSZ = 640                # tested 640 vs 1024 on sample frames: no gain
YOLO_CONF = 0.25                # tune on the hand-labelled validation sample
YOLO_BATCH = 64
COCO_KEEP = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VEHICLES = ["car", "motorcycle", "bus", "truck", "bicycle"]

# Passenger Car Units: converts a mixed vehicle count into "car equivalents"
# (typical traffic-engineering values; motorcycles take far less road space).
PCU = {"car": 1.0, "motorcycle": 0.33, "bicycle": 0.2, "bus": 2.5, "truck": 2.0}

# Small CCTV frames often show a rider as "person" without the motorcycle.
# A person standing inside the learned road area is counted as a motorcycle.
PERSON_ON_ROAD_AS_MOTORCYCLE = True
ROAD_GRID = 24                  # road-mask resolution (cells per side)
STATIC_BIN = 0.04               # box quantisation for parked-vehicle detection
STATIC_MIN_SHARE = 0.30         # box present in >=30% of frames -> parked

# ------------------------------------------------------------ data quality
BLANK_STD = 6.0                 # grayscale std below this = blank / no signal
VIEW_SHIFT_BITS = 22            # dHash distance (of 64) = camera moved
MAX_INTERP_GAP = 3              # interpolate gaps of up to 3 slots (30 min)

# --------------------------------------------------------- congestion target
LEVEL_CUTS = (0.40, 0.80)       # per-camera percentiles -> Low / Medium / High
LEVELS = ["Low", "Medium", "High"]
RAIN_MM = 0.5                   # hourly precipitation counted as "raining"

# ---------------------------------------------------------------- scraping
USER_AGENT = "BKK-Traffic-Pulse student project (Chulalongkorn 2190513)"
POI_RADII_M = (300, 500, 1000)


def ensure_dirs() -> None:
    for p in (RAW, INTERIM, EXTERNAL, PROCESSED, MODELS, REPORTS,
              INTERIM / "detections", EXTERNAL / "cache"):
        p.mkdir(parents=True, exist_ok=True)
