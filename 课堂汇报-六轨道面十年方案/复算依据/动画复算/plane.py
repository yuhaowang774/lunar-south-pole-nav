"""Rotate the local 3D view of measured LOS unit vectors to the edge of their least-squares plane."""

import math
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

OUT = Path("results")
d = pd.read_csv(OUT / "geometry_1645.csv")
P = d[["u_east", "u_north", "u_up"]].values
assert np.allclose(np.linalg.norm(P, axis=1), 1)
u, s, v = np.linalg.svd(P[:5] - P[:5].mean(0))
N = v[-1] * np.sign(v[-1, -1])
h = N @ P[:5].mean(0)
rp = np.sqrt(1 - h * h)
# Horizontal screen direction in the fitting plane. This orientation separates the five endpoints in the side view.
X = np.array([0.80364046, 0.59442704, 0.02860948])
X -= N * (N @ X)
X /= np.linalg.norm(X)
Y = np.cross(N, X)
assert np.max(np.abs((h - P @ N) * 1000 - d.deltaP_mm.values)) < 1e-8
W = 1680
H = 1200
fps = 30
dur = 28
bg = np.array([7, 18, 32])
aqua = (93, 239, 220)
gold = (255, 200, 98)
white = (246, 250, 255)
fog = (174, 198, 217)
rz = np.linspace(0, 2 * np.pi, 241, endpoint=True)
az = np.linspace(0, 2 * np.pi, 181)
loops = []


def dirs(azi, ele):
    c = np.cos(ele)
    return np.stack(np.broadcast_arrays(c * np.sin(azi), c * np.cos(azi), np.sin(ele)), axis=-1)


for e in np.arange(0, 90, 15):
    loops.append((dirs(az, np.deg2rad(e)), 0 if e == 0 else 1))
for a in range(0, 360, 20):
    loops.append((dirs(np.deg2rad(a), np.linspace(0, np.pi / 2, 60)), 1))
disk = h * N + rp * (np.cos(rz)[:, None] * X + np.sin(rz)[:, None] * Y)


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * t * (10.0 + t * (-15.0 + 6 * t))


def mix(a, b, t):
    return tuple(round(va * (1.0 - t) + vb * t) for va, vb in zip(a, b))


def pp(listxy):
    return np.rint(np.asarray(listxy) * 16).astype("int32")


def stroke(pic, xy, col, w=2):
    cv2.polylines(pic, [pp(xy)], False, col, w, cv2.LINE_AA, 4)


def dot(pic, p, r, col):
    cv2.circle(pic, pp(p), int(r * 16), col, -1, cv2.LINE_AA, 4)


def tri(pic, p, size, col):
    cv2.fillConvexPoly(
        pic, pp(p + np.array([[0, -1.12], [-1, 0.72], [1, 0.72]]) * size), col, cv2.LINE_AA, 4
    )


@lru_cache(None)
def ff(sz):
    return ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", sz)


def label(draw, x, y, z, size, c=white, al="m", edge=5):
    font = ff(size)
    a, b, e, f = draw.textbbox((0, 0), z, font=font)
    x -= a if al == "l" else e if al == "r" else (a + e) * 0.5
    draw.text(
        (round(x), round(y - (b + f) * 0.5)),
        z,
        font=font,
        fill=c,
        stroke_width=edge,
        stroke_fill=(6, 19, 35),
    )


def make(t, debug=False):
    turn = ease((t - 3.2) / 8.8) * (1 - ease((t - 22.5) / 5.5))
    show = ease((t - 14) / 1.35) * (1 - ease((t - 21.35) / 1.15))
    ang = np.deg2rad(77 * (1 - turn))
    up = N * np.cos(ang) + Y * np.sin(ang)
    scale = 595 + 127 * turn
    m = np.stack([X, -up], axis=1) * scale
    o = np.array([W / 2.0, 745 + 176 * turn])

    def project(v):
        return v @ m + o

    obs = project(P)
    out = np.full((H, W, 3), bg, dtype=np.uint8)
    # Project visible and far arcs in the actual local tangent frame. Camera rays are orthographic.
    for xyz, kind in loops:
        xy = project(xyz)
        stroke(out, xy, (25, 49, 69) if kind else (40, 72, 94), 2 if kind else 3)
    # Unit hemisphere is cropped below the receiver and above the footer.
    y0 = 1008
    y1 = 1097
    out[y0:y1] = (
        ((out[y0:y1] - bg) * (np.linspace(1, 0, y1 - y0)[:, None, None]) + bg)
        .round()
        .astype("uint8")
    )
    out[y1:] = bg
    # Draw a translucent plane bounded by the true small circle on the sphere.
    bound = project(disk)
    shadow = out.copy()
    cv2.fillConvexPoly(shadow, pp(bound), (38, 128, 159), cv2.LINE_AA, 4)
    cv2.addWeighted(shadow, 0.29, out, 0.71, 0, dst=out)
    stroke(out, bound, (121, 194, 225), 4)
    for i in range(-4, 5):
        a = rp * i / 5
        b = math.sqrt(rp * rp - a * a)
        for b1, b2 in [(X, Y), (Y, X)]:
            pts = project(np.array([N * h + a * b1 + b * b2, N * h + a * b1 - b * b2]))
            stroke(out, pts, mix((49, 110, 143), (97, 159, 186), turn), 1)
    # The intersections with the fit are distinct from the unit-vector endpoints.
    if turn > 0.985:
        pair = project(np.array([N * h - X * 1.015, N * h + X * 1.015]))
        stroke(out, pair, mix(tuple(bg), (127, 193, 222), ease((turn - 0.985) / 0.015)), 3)
    for j, p in enumerate(obs):
        if j > 4 and show < 0.001:
            continue
        c = aqua if j < 5 else gold
        amp = 1 if j < 5 else show
        hull = mix(tuple(bg), c, 0.79 * amp)
        stroke(out, [o, p], mix(tuple(bg), c, 0.14 * amp), 10)
        stroke(out, [o, p], hull, 4)
        if j >= 5:
            end = project(P[j] + N * (h - P[j] @ N))
            gap = int(np.linalg.norm(end - p) // 18)
            if gap:
                for z in range(gap):
                    stroke(
                        out,
                        [p + (end - p) * z / gap, p + (end - p) * (z + 0.49) / gap],
                        mix(tuple(bg), gold, show * 0.85),
                        3,
                    )
    for j, p in enumerate(obs):
        if j < 5:
            dot(out, p, 21, (6, 22, 40))
            dot(out, p, 17, white)
            dot(out, p, 14, aqua)
            dot(out, p + [-4, -4], 4, (221, 255, 249))
        elif show > 0.001:
            tri(out, p, 24, (6, 22, 40))
            tri(out, p, 20, mix(tuple(bg), white, show))
            tri(out, p, 16, mix(tuple(bg), gold, show))
    if show > 0.01:
        stroke(out, [obs[5] + [18, 10], obs[5] + [90, 61]], mix(tuple(bg), gold, show), 3)
    dot(out, o, 18, (6, 20, 37))
    dot(out, o, 14, white)
    dot(out, o, 9, (239, 109, 98))
    im = Image.fromarray(out)
    dr = ImageDraw.Draw(im)
    label(dr, 47, 59, "16:45 UTC", 43, white, "l")
    label(dr, W - 47, 59, "卫星视线", 41, aqua, "r")
    if show > 0.001:
        label(dr, W - 47, 125, "信标视线", 41, mix(tuple(bg), gold, show), "r")
    label(dr, *[o[0], o[1] + 59], "P1", 43)
    start = np.array([[-60, -26], [3, -54], [-17, -54], [-3, -54], [68, 2]])
    finish = np.array([[-42, -54], [0, -54], [-22, -54], [0, -54], [41, -54]])
    shifts = np.vstack(
        [start + (finish - start) * ease((turn - 0.13) / 0.54), [133, 65], [72, 8], [7, 60]]
    )
    if debug:
        print(t, obs.round().astype(int).tolist(), (obs + shifts).round().astype(int).tolist())
    for j, p in enumerate(obs):
        if j >= 5 and show < 0.001:
            continue
        c = aqua if j < 5 else mix(tuple(bg), gold, show)
        label(dr, *(p + shifts[j]), d.source[j], 43, c)
    if t < 4.5 or t > 25.7:
        cap = "从 P1 出发，把每条视线缩放到单位长度"
    elif t < 10.5 or t > 22.3:
        cap = "从侧面看五个端点的拟合平面"
    elif t < 14:
        cap = "五个卫星方向的端点几乎共面"
    else:
        cap = "三座信标的方向偏离了这个平面"
    label(dr, W / 2, 1131, cap, 47, white)
    return im


def render():
    pipe = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{W}x{H}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-vf",
            "scale=out_color_matrix=bt709",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-profile:v",
            "high",
            "-level:v",
            "4.1",
            "-threads",
            "6",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(OUT / "plane.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    for k in range(dur * fps):
        if k % 120 == 0:
            print("render", k, flush=True)
        pipe.stdin.write(make(k / fps).tobytes())
    pipe.stdin.close()
    assert pipe.wait() == 0


if __name__ == "__main__":
    if "render" in sys.argv:
        render()
    else:
        for i in [0, 6, 7, 8, 9, 10, 13, 18]:
            make(i, True).save(OUT / f"plane{i}.png")
