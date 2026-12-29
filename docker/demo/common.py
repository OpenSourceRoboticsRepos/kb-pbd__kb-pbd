"""Shared helpers: released recordings, 50-frame pieces, output folder."""
import csv
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("OUT_DIR", "."))
RECORDINGS = ["idle", "index_finger_extension", "tripod", "small_diameter", "tip_pinch"]  # label 0..4
GRASPS = RECORDINGS[1:]
LENGTH = 50


def load(name):
    return np.loadtxt(REPO / "dataset" / name / "data.txt")


def pieces():
    """Consecutive 50-frame pieces, cut as in data_loader.py. Returns x, recording index, piece index."""
    xs, ys, ks = [], [], []
    for label, name in enumerate(RECORDINGS):
        raw = load(name)
        n = len(raw) // LENGTH
        xs.append(raw[: n * LENGTH].reshape(n, LENGTH, 63))
        ys += [label] * n
        ks += list(range(n))
    return np.concatenate(xs), np.array(ys), np.array(ks)


def write_csv(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=1), encoding="utf-8")
