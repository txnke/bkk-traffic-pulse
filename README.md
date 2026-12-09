# BKK Traffic Pulse

**From 61,319 Bangkok CCTV snapshots to a city-wide traffic dashboard.**
2190513 Data Science (ICE), Chulalongkorn University, Project 2026/1 · Team *hopeless europeans*:
Tom Linke and Jacopo Franco Letterese.

- Video: [YouTube link]
- Live dashboard: [Streamlit link]
- Slides: [`slides/main.pdf`](slides/main.pdf)

![dashboard](slides/figures/dash_weather_and_air.jpg)

## What it does

100 BMA traffic cameras took a picture about every 10 minutes between 06:00 and 22:00,
from Tue 25 to Mon 31 Aug 2026. The pipeline checks every image, counts vehicles with
YOLO11s, cleans the counts (parked cars, riders, road masks, PCU) and builds one table per
camera and 10-minute slot. It adds five scraped or API datasets (Open-Meteo weather and air
quality, OpenStreetMap points of interest and Nominatim addresses, Wikipedia districts),
analyses temporal and spatial patterns, trains a Low / Medium / High congestion classifier
tracked in MLflow, and presents everything in a Streamlit dashboard. As extras it serves the
results through a FastAPI REST API and an MCP server.

Main findings: weekday traffic stays 11–42 % above average from 07:00 to 18:00 (no lunch
dip); 7 corridors have a sharp evening rush; weekends are 20 % quieter except near markets
(Chatuchak +25 %); rain of 2 mm/h or more raises road occupancy by about 3 % and comes with
more jams. The best model reaches macro F1 0.50 on an unseen test day (baseline 0.20).

| Grading item | Where |
|---|---|
| Component 1: Data engineering (incl. cleansing and preparation) | `src/de/*`, notebook 01 |
| Required: web scraping / APIs (5 datasets, 3 providers) | `src/scraping/*`, notebook 02 |
| Component 2: Data science | `src/analysis/*`, `src/ml/*`, notebooks 03–04 |
| Component 3: Visualization | `app/` (Streamlit, 6 pages), charts shared with the slides in `src/viz/figures.py` |
| Component 4: Insights | dashboard, slides, video |
| Extras | detector validation with hand-labelled images, MLflow, REST API, MCP server, unit tests |

The raw images are not in this repository; the course provides them on Google
Drive. Everything the dashboard needs (processed tables, reports, models) is included.

## How to run it

Everything heavy runs on Google Colab; the laptop only runs the dashboard. The
click-by-click version is the separate step-by-step guide.

1. Upload `bkk-traffic-pulse.zip` to *My Drive* and add a shortcut to the lecturer's
   `100_cameras` folder.
2. Colab, GPU runtime: `notebooks/00_colab_run_detection.ipynb` (inventory, quality checks,
   detection, counts, labelling form for 100 validation images).
3. Colab, opened from Drive, *Run all* in order: notebooks `01` (data engineering, builds
   the analysis table), `02` (scraping + weather join), `03` (analysis), `04` (models, MLflow,
   API test; writes `requirements-lock.txt`).
4. Laptop: download the project folder from Drive, then
   ```bash
   python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
   pip install -r requirements.txt -r requirements-lock.txt
   streamlit run app/Home.py
   ```

The CLI runs the same stages without notebooks:
`python -m src.pipeline inventory quality detect counts aggregate scrape analyze train`.
For a demo without the real data run `python scripts/make_synthetic.py`; the app then shows a
DEMO banner.

## Repository layout

```
src/config.py        all paths, thresholds and constants in one place
src/de/              inventory, quality, detect, vehicles, metadata, aggregate, validation
src/scraping/        weather (Open-Meteo), osm (Overpass), districts (Nominatim + Wikipedia)
src/analysis/        patterns, clustering, weather_effect, anomalies
src/ml/              features (ml_df, leakage guards), train (Pipeline + GridSearchCV + MLflow)
src/serve/           service (shared logic), api (FastAPI), mcp_server (FastMCP)
src/viz/figures.py   every chart, shared by the dashboard and the slides
src/pipeline.py      CLI: python -m src.pipeline <stage ...>
app/                 Streamlit dashboard
notebooks/           00 Colab detection, 01 DE, 02 scraping, 03 insights, 04 ML/MLOps
scripts/             make_synthetic.py (demo data), export_figures.py (charts -> slides/figures)
tests/               offline unit tests (pytest)
docs/                architecture diagram, Gen-AI usage statement
slides/              main.tex (Beamer, compile with XeLaTeX), main.pdf, figures/, script.md
```

## Serving

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
mlflow models serve -m "models:/bkk_congestion_planner/1" -p 5001 --env-manager local
uvicorn src.serve.api:app --reload          # http://127.0.0.1:8000/docs
python -m src.serve.mcp_server              # MCP (stdio) for Claude Desktop / Cursor
```

## Key design decisions

- **Time comes from the file name, not the image overlay.** Camera clocks that photograph
  the same moment disagree by more than 10 minutes, in five different formats.
- **An invalid image means missing data, not zero traffic.** Frozen feeds are detected by md5,
  placeholder images by md5 shared across cameras, and moved cameras by dHash.
- **Day and night come from the sun's elevation** at each camera, not from fixed clock hours.
- **Counts are cleaned per camera.** Parked vehicles are removed, riders are not
  double-counted, and pedestrians "on the road" are counted as motorcycles inside a road mask
  learned from the data.
- **Comparisons between cameras are relative.** Zoom and road width differ, so the main
  measure is a congestion index: the percentile of a camera's PCU within its own week.
- **The ML set-up is leakage-proof.** CV leaves one day out, the test set is the last day,
  thresholds come from training days only, and the target is never imputed.
- **Claims stay honest.** The rain effect is a matched comparison with a bootstrap CI, and
  detector error is measured on a labelled sample.

See `docs/genai_usage.md` for where and why generative AI was used.
