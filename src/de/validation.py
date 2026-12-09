"""How accurate are the vehicle counts? A small hand-labelled validation set.

A detector trained on COCO has never seen Bangkok CCTV, so we measure it:
1. `make_label_sheet` draws a stratified sample (day/twilight/night x cameras)
   and exports the images + an empty CSV.
2. Group members count cars / motorcycles / heavy vehicles by eye (~150
   images, ~1 hour when split between 5 people).
3. `evaluate` reports MAE and bias per light condition, and `tune_conf`
   picks the confidence threshold that minimises the counting error -
   hyper-parameter tuning on a validation set, never on the analysis data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.de.inventory import ImageSource

LABEL_COLS = ["true_car", "true_motorcycle", "true_heavy"]


def make_label_sheet(frames: pd.DataFrame, source: ImageSource, n: int = 100,
                     out_dir: Path | None = None, seed: int = 0) -> pd.DataFrame:
    out_dir = Path(out_dir or config.DATA / "validation")
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    v = frames[frames["valid"]]
    share = {"day": .5, "twilight": .2, "night": .3}
    parts = [v[v["light"] == k].sample(min(int(n * s), (v["light"] == k).sum()), random_state=seed)
             for k, s in share.items()]
    sheet = pd.concat(parts)[["frame_id", "camera_id", "slot_ts", "light", "path"]]
    for fid, p in zip(sheet["frame_id"], sheet["path"]):
        (out_dir / "images" / f"{fid}.jpg").write_bytes(source.read_bytes(p))
    for c in LABEL_COLS:
        sheet[c] = np.nan
    sheet.to_csv(out_dir / "labels_todo.csv", index=False)
    return sheet


RULES = ("<b>Count what is ON THE ROAD and moving or waiting in traffic.</b> "
         "Do not count clearly parked vehicles. Car = cars, pickups, vans, taxis, tuk-tuks. "
         "Motorcycle = every motorbike (with or without rider). Bus/truck = buses and lorries. "
         "Too dark or too far to tell? Give your best guess - that is the honest test.")


def label_in_notebook(val_dir: Path | None = None):
    """Click-through labelling form for Colab/Jupyter: image, three numbers,
    'Save & next'. Saves after every image to labels.csv, so it can be
    stopped and resumed at any time."""
    import ipywidgets as w
    from IPython.display import display

    val_dir = Path(val_dir or config.DATA / "validation")
    todo = pd.read_csv(val_dir / "labels_todo.csv", dtype={"frame_id": str})
    out_csv = val_dir / "labels.csv"
    done = pd.read_csv(out_csv, dtype={"frame_id": str}) if out_csv.exists() else todo.iloc[0:0].copy()
    remaining = todo[~todo["frame_id"].isin(done["frame_id"])].reset_index(drop=True)
    state = {"i": 0, "done": done}

    head = w.HTML(RULES)
    info = w.HTML()
    img = w.Image(format="jpg", width=704)
    boxes = {c: w.BoundedIntText(value=0, min=0, max=300, description=d, layout=w.Layout(width="170px"))
             for c, d in [("true_car", "Cars"), ("true_motorcycle", "Motorbikes"), ("true_heavy", "Bus/truck")]}
    btn = w.Button(description="Save & next", button_style="primary")

    def show():
        if state["i"] >= len(remaining):
            info.value = f"<b>All {len(todo)} images labelled - saved to {out_csv.name}. Done!</b>"
            btn.disabled = True
            return
        r = remaining.iloc[state["i"]]
        img.value = (val_dir / "images" / f"{r['frame_id']}.jpg").read_bytes()
        info.value = f"Image {len(state['done']) + 1} of {len(todo)} (camera {r['camera_id']}, {r['light']})"
        for b in boxes.values():
            b.value = 0

    def save(_):
        r = remaining.iloc[[state["i"]]].copy()
        for c, b in boxes.items():
            r[c] = b.value
        state["done"] = pd.concat([state["done"], r], ignore_index=True)
        state["done"].to_csv(out_csv, index=False)
        state["i"] += 1
        show()

    btn.on_click(save)
    show()
    display(w.VBox([head, info, img, w.HBox(list(boxes.values())), btn]))


def extend_label_sheet(frames: pd.DataFrame, source: ImageSource, n: int = 20,
                       out_dir: Path | None = None, seed: int = 1) -> int:
    """Add dusk/night images (the hard cases) to an existing sheet. Labels
    already typed are kept; the form simply shows the new images next."""
    out_dir = Path(out_dir or config.DATA / "validation")
    sheet = pd.read_csv(out_dir / "labels_todo.csv", dtype={"frame_id": str})
    if sheet["frame_id"].str.startswith("x").any():
        return 0                                  # already extended once
    pool = frames[frames["valid"] & frames["light"].isin(["night", "twilight"])
                  & ~frames["path"].isin(sheet["path"])]
    add = pool.sample(min(n, len(pool)), random_state=seed)[["frame_id", "camera_id", "slot_ts", "light", "path"]]
    add = add.assign(frame_id=[f"x{i}" for i in add["frame_id"]])      # own ids: never clash with old ones
    for fid, p in zip(add["frame_id"], add["path"]):
        (out_dir / "images" / f"{fid}.jpg").write_bytes(source.read_bytes(p))
    for c in LABEL_COLS:
        add[c] = np.nan
    pd.concat([sheet, add], ignore_index=True).to_csv(out_dir / "labels_todo.csv", index=False)
    return len(add)


def _attach(labels: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Labels are matched to the CURRENT frames by image path; the light
    condition is taken from the current frames too (ids may have changed)."""
    lab = labels.dropna(subset=LABEL_COLS).drop(columns=["frame_id", "light"], errors="ignore")
    return lab.merge(frames[["path", "frame_id", "light"]], on="path", how="inner")


def evaluate(labels: pd.DataFrame, fc: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    m = _attach(labels, frames).merge(fc.drop(columns="camera_id", errors="ignore"), on="frame_id")
    m["pred_heavy"] = m["n_bus"] + m["n_truck"]
    rows = []
    for light, g in list(m.groupby("light")) + [("all", m)]:
        for true, pred in [("true_car", "n_car"), ("true_motorcycle", "n_motorcycle"),
                           ("true_heavy", "pred_heavy")]:
            err = g[pred] - g[true]
            rows.append({"light": light, "class": true.replace("true_", ""), "n_images": len(g),
                         "mae": err.abs().mean(), "bias": err.mean(),
                         "recall_proxy": g[pred].sum() / max(g[true].sum(), 1)})
    return pd.DataFrame(rows)


def tune_conf(labels: pd.DataFrame, det: pd.DataFrame, frames: pd.DataFrame,
              grid=(0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)) -> pd.DataFrame:
    """Total-vehicle MAE for several confidence thresholds (raw boxes, persons
    on the road not included - a simple, transparent check)."""
    lab = _attach(labels, frames)
    truth = lab.set_index("frame_id")[LABEL_COLS].sum(1)
    veh = det[det["cls"].isin(["car", "motorcycle", "bus", "truck"]) & det["frame_id"].isin(truth.index)]
    out = []
    for t in grid:
        pred = veh[veh["conf"] >= t].groupby("frame_id").size().reindex(truth.index, fill_value=0)
        out.append({"conf": t, "mae": (pred - truth).abs().mean(), "bias": (pred - truth).mean()})
    return pd.DataFrame(out)


def corrected_mix(fc: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Vehicle mix as detected and corrected by the measured detection rates.

    detected / (detected per true vehicle) = estimated true count. With ~70
    labelled images this is a rough estimate, presented as such.
    """
    rate = ev[ev["light"] == "all"].set_index("class")["recall_proxy"]
    det = pd.Series({"car": fc["n_car"].sum(), "motorcycle": fc["n_motorcycle"].sum(),
                     "heavy": fc["n_bus"].sum() + fc["n_truck"].sum()})
    est = det / rate.reindex(det.index)
    return pd.DataFrame({"detected_share": det / det.sum(), "corrected_share": est / est.sum(),
                         "detection_rate": rate.reindex(det.index)})
