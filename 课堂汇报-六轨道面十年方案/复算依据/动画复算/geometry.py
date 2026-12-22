"""Reproduce the classroom examples from the first simulated day."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SIM = Path(os.getenv("SIM", Path(__file__).resolve().parents[3] / "月面局部导航仿真"))
sys.path.insert(0, str(SIM / "scripts"))
import site_geometry as g

folder = Path("results")
d = np.load(folder / "day1.npz")
ti = 1005
assert np.flatnonzero(d["sky"][ti]).tolist() == [3, 4, 5, 6, 7], (
    "This example presumes the S4-S8 snapshot."
)
sl = d["fixed"][ti][d["sky"][ti]]
basis = np.vstack([g.east, g.north, g.up])
p = (sl - g.USER_POS) @ basis.T * 1e3
b = np.array(g.beacon_rows(g.beacons3))
u = -b[:, :3]
w = (
    u
    * (np.array([k["dist_km"] for k in g.beacons3]) / np.linalg.norm(u[:, :2], axis=1) * 1000)[
        :, None
    ]
)
p = np.vstack([p, w])
r = np.linalg.norm(p, axis=1)
U = p / r[:, None]
ids = ["S4", "S5", "S6", "S7", "S8", "B1", "B2", "B3"]
a, s, v = np.linalg.svd(U[:5] - np.mean(U[:5], axis=0))
n = v[-1] * np.sign(v[-1, -1])
h = n @ np.mean(U[:5], axis=0)
dP = h - U @ n
print(
    "normal", n, "vertical angle", np.degrees(np.arccos(n[2])), "b", h, "responses in mm", dP * 1000
)
out = pd.DataFrame(
    np.column_stack([p, U, dP * 1000, r]),
    columns=["east_m", "north_m", "up_m", "u_east", "u_north", "u_up", "deltaP_mm", "distance_m"],
)
out.insert(0, "source", ids)
out.to_csv(folder / "geometry_1645.csv", index=False, float_format="%.14g")
geo = np.column_stack([-U, np.ones(8)])
for hh in [geo[:5], geo]:
    print("VDOP", np.linalg.norm(np.linalg.pinv(hh)[2]), "cond(H)", np.linalg.cond(hh))
# Solve a noise-free snapshot to illustrate four-parameter iterative least squares, b in metres.
obs = r + 30.0
x = np.array([100.0, -100.0, 50.0, 0.0])
rows = []
for i in range(4):
    pred_r = np.linalg.norm(x[:3] - p, axis=1)
    rows.append([i, *x, np.linalg.norm(x[:3]), np.sqrt(np.mean((obs - pred_r - x[-1]) ** 2))])
    H = np.column_stack([(x[:3] - p) / pred_r[:, None], np.ones(8)])
    increment = np.linalg.lstsq(H, obs - pred_r - x[-1], rcond=None)[0]
    x += increment
frame = pd.DataFrame(
    rows,
    columns=[
        "iteration",
        "east_m",
        "north_m",
        "up_m",
        "clock_m",
        "position_error_m",
        "residual_rms_m",
    ],
)
print(frame.to_string(index=False))
frame.to_csv(folder / "solve_1645.csv", index=False, float_format="%.10g")
assert frame.iloc[2].position_error_m < 0.001 and np.linalg.norm(x[:3]) < 1e-6
for angle in [60, 21]:
    print(angle, -np.sin(np.radians(angle)))
