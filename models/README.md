Trained congestion models (scikit-learn 1.6.1 pipelines, saved with joblib and gzip-compressed):

- congestion_planner.joblib – Random Forest, calendar + weather + place features
- congestion_nowcast.joblib – Random Forest, + recent traffic
- congestion_unseen_camera.joblib – Decision Tree, for cameras not seen in training

Load with `joblib.load(path)`; joblib reads the compression automatically.
Re-create with notebook 04 (`python -m src.pipeline train`).
