"""Unit tests for data-engineering helpers: python -m pytest tests"""
import numpy as np
import pandas as pd

from src.de import aggregate, inventory, vehicles


def test_timestamp_patterns():
    cases = {"137/137_20260825_093000.jpg": "2026-08-25 09:30:00",
             "cam137_2026-08-25_09-45-12.jpg": "2026-08-25 09:45:12",
             "x/25-08-2026_10-00-00.jpg": "2026-08-25 10:00:00"}
    for name, expected in cases.items():
        ts, src = inventory.parse_timestamp(name)
        assert str(ts) == expected and src == "filename"
    ts, src = inventory.parse_timestamp("137_1787650200.jpg")      # unix epoch (UTC)
    assert src == "epoch" and ts.hour == (pd.Timestamp(1787650200, unit="s").hour + 7) % 24


def test_camera_id_parsing():
    known = {137, 1815}
    assert inventory.parse_camera_id("cctv_images/137/a.jpg", known) == 137
    assert inventory.parse_camera_id("cctv_images/cam_1815_2026.jpg", known) == 1815
    assert inventory.parse_camera_id("other/999/a.jpg", known) is None


def test_short_gaps():
    s = pd.Series([1, np.nan, 3, np.nan, np.nan, np.nan, 7])
    assert list(aggregate.short_gaps(s, 2)) == [False, True, False, False, False, False, False]


def test_static_and_riders():
    n = 10
    parked = pd.DataFrame({"frame_id": range(n), "cls": "car", "x1": .1, "y1": .5, "x2": .2, "y2": .6})
    moving = pd.DataFrame({"frame_id": range(n), "cls": "car", "x1": np.linspace(.3, .8, n),
                           "y1": .5, "x2": np.linspace(.4, .9, n), "y2": .6})
    veh = pd.concat([parked, moving], ignore_index=True)
    flags = vehicles.static_flags(veh, n)
    assert flags[:n].all() and not flags[n:].any()

    mask = np.zeros((vehicles.G, vehicles.G), np.uint8)
    mask[12:, :] = 1                                   # road = lower half
    per = pd.DataFrame({"frame_id": [0, 0, 0], "x1": [.50, .10, .30], "y1": [.40, .20, .60],
                        "x2": [.54, .14, .34], "y2": [.55, .30, .75]})
    two = pd.DataFrame({"frame_id": [0], "x1": [.49], "y1": [.45], "x2": [.56], "y2": [.62]})
    lab = vehicles.assign_persons(per, two, mask)
    assert list(lab) == ["rider", "pedestrian", "motorcycle"]
