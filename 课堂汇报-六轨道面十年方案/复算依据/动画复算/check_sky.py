"""Decode the all-sky replay, checking the plotted satellite centres, highlighted IDs and holds against the ephemeris."""

import cv2
import numpy as np
import pandas as pd

d = np.load("results/day1.npz")
s = pd.read_csv("results/sky_audit.csv")
x = (
    (491 - 453.5 * (90 - d["el"][:1440]) / 90 * np.sin(np.deg2rad(d["az"][:1440])))
    .round()
    .astype(int)
)
y = (
    (480 - 453.5 * (90 - d["el"][:1440]) / 90 * np.cos(np.deg2rad(d["az"][:1440])))
    .round()
    .astype(int)
)
sky = d["sky"][:1440].astype(bool)
film = cv2.VideoCapture("results/sky.mp4")
idx = np.repeat(
    np.arange(1440), [1 + {0: 90, 720: 60, 900: 60, 1005: 150}.get(i, 0) for i in range(1440)]
)
assert len(idx) == 1800
assert [idx[a] for a in [0, 810, 1050, 1215]] == [0, 720, 900, 1005]
for fr, minute in enumerate(idx):
    ok, pix = film.read()
    assert ok and pix.shape == (960, 1920, 3)
    for j, x0 in enumerate(np.linspace(1046, 1818, 8).round().astype(int)):
        bright = (pix[308:366, x0 - 35 : x0 + 35, 1] > 175).sum()
        assert bool(bright > 110) == bool(sky[minute, j]), (fr, minute, j, "readout", bright)
    shown = np.flatnonzero(sky[minute])
    marker = pix[y[minute, shown], x[minute, shown]]
    assert ((marker[:, 1] > 175) & (marker[:, 0] > 150) & (marker[:, 2] < 133)).all(), (
        fr,
        minute,
        marker,
    )
    assert s["count"][minute] == len(shown)
assert not film.read()[0]
film.release()
print(
    "PASS 1800/1800 decoded frames, all illuminated S1-S8 IDs and corresponding sky dots, plus four timeline holds"
)
