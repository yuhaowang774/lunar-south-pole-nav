"""P1 all-sky replay from the project's controlled, minute-sampled lunar ephemeris and its LOLA grid.
An equidistant upward-looking fisheye uses north at the top, east at left, west at right.
"""

import functools
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

SIM = Path(os.getenv("SIM", Path(__file__).resolve().parents[3] / "月面局部导航仿真")).resolve()
sys.path.insert(0, str(SIM / "scripts"))
import site_geometry as g

OUT = Path("results")
OUT.mkdir(exist_ok=True)
d = np.load(OUT / "day1.npz")
df = pd.read_csv(OUT / "hybrid1_day1.csv")
T = 1440
fps = 30
holds = {0: 90, 720: 60, 900: 60, 1005: 150}
W, H = 1920, 960
cx, cy = 491, 480
R = 453.5


def polar(az, el):
    z = np.radians(az)
    rr = R * (90 - np.asarray(el)) / 90
    return cx - rr * np.sin(z), cy - rr * np.cos(z)


def sky2ll(azs, dist):
    ang = np.asarray(dist) / g.R_MOON
    h = np.sin(ang)[None, :]
    v = np.cos(ang)[None, :]
    north = np.cos(azs)[:, None]
    east = np.sin(azs)[:, None]

    def vec(k):
        return v * g.up[k] + h * (east * g.east[k] + north * g.north[k])

    factor = 2 * g.R_MOON / (1 - vec(2))
    x = factor * vec(1)
    y = factor * vec(0)
    return g.OFF - g.ROW0 - y / g.PIX_KM, g.OFF - g.COL0 + x / g.PIX_KM


def terrain_texture():
    # Spherical DEM reprojection. For each azimuth the first terrain sample reaching
    # the ray's elevation is the visible slope. The sky mask uses the project's exact 720 bins.
    start = time.time()
    a = np.deg2rad(np.arange(4608) * (360.0 / 4608))
    rg = np.arange(0.02, 13.3, 0.005)
    se = np.sin(rg / g.R_MOON)
    ce = np.cos(rg / g.R_MOON)
    engine = np.empty((len(a), 512), np.float32)
    hmap = np.empty(len(a))
    elevs = np.linspace(0, 23.2, engine.shape[1])
    # Approximate unshadowed relief lighting, so features can be read in a shadowed crater.
    m = g.H_KM.astype("float64")
    su, sv = np.gradient(gaussian_filter(m, 0.65), g.PIX_KM)
    nx = -sv
    ny = su
    orient = 1 / np.sqrt(nx**2 + ny**2 + 1)
    lx = 0.68
    ly = -0.665
    lz = 0.31
    diff = orient * (nx * lx + ny * ly + lz)
    ao = m - gaussian_filter(m, 3.3)
    fine = m - gaussian_filter(m, 0.9)
    intensity = np.clip(126 + 110 * diff + 700 * ao + 2000 * fine, 32, 240).astype("float32")
    for startaz in range(0, len(a), 128):
        stop = min(startaz + 128, len(a))
        rr, cc = sky2ll(a[startaz:stop], rg)
        rad = g.R_MOON + map_coordinates(m, (rr, cc), order=1, mode="nearest")
        phi = np.degrees(np.arctan2(rad * ce - (g.R_MOON + g.USER_H + 0.002), rad * se))
        samples = map_coordinates(intensity, (rr, cc), order=1, mode="nearest")
        for n, pp in enumerate(phi):
            # Actual continuous DEM silhouette can differ fractionally from the binned one.
            top = pp.max()
            hmap[n + startaz] = top
            imax = np.maximum.accumulate(pp)
            knot = np.flatnonzero(np.r_[True, np.diff(imax) > 0])
            values = elevs * top / g.horizon_at(a[startaz + n] * 180 / np.pi)
            engine[startaz + n] = np.interp(values, pp[knot], samples[n, knot])
    print(
        "DEM texture",
        time.time() - start,
        "s ; continuous skyline",
        hmap.min(),
        hmap.max(),
        flush=True,
    )
    return engine


def apply_terrain(field):
    # Produce an angular view, without stretching any source photograph.
    py, px = np.mgrid[:H, :1024]
    rr = np.hypot(px - cx, py - cy) / R
    e = 90.0 * (1 - rr)
    a = np.degrees(np.arctan2(-(px - cx), -(py - cy))) % 360.0
    hor = g.horizon_at(a)
    sky = e > hor
    mask = (rr <= 1) & ~sky
    val = map_coordinates(
        field,
        (
            (a / 360 * field.shape[0]) % field.shape[0],
            np.clip(e / 23.2 * (field.shape[1] - 1), 0, field.shape[1] - 1),
        ),
        order=1,
        mode="grid-wrap",
    )
    # Retain the real terrain relief near the rim. Tail off to deep grey near the local horizontal.
    val = val * (0.52 + 0.48 * np.minimum(1, np.clip(e / 17, 0, 1))) * 0.94
    return sky, mask, val, rr


az, el = g.sat_enu(d["fixed"][:T])
sky = el > g.horizon_at(az)
assert np.array_equal(sky, d["sky"][:T]) and np.array_equal(sky.sum(1), df.sat_count.values[:T])
assert sky[0].tolist() == [True] * 7 + [False]
sx, sy = polar(az, el)
B = g.beacons3
bx, by = polar(np.asarray([b["az"] for b in B]), np.asarray([b["el"] for b in B]))
if __name__ == "__main__" and "dem" in sys.argv:
    np.save(OUT / "angular_cut.npy", terrain_texture())
    print("DEM done")
    raise SystemExit

WHITE = "#F9FBFF"
aqua = "#62F2DD"
gold = "#FFCC68"
fog = "#B6C7D8"
navy = "#071323"


def font_path(weight, latin):
    return "C:/Windows/Fonts/" + (
        ("segoeuib.ttf" if weight else "segoeui.ttf")
        if latin
        else ("msyhbd.ttc" if weight else "msyh.ttc")
    )


@functools.cache
def font(size, bold=True, latin=False):
    return ImageFont.truetype(font_path(bold, latin), size)


def label(draw, x, y, s, sz=30, color=WHITE, anchor="mm", bold=True, edge=0, latin=False):
    ft = font(sz, bold, latin)
    x0, y0, x1, y1 = draw.textbbox((0, 0), s, font=ft)
    xa = {"l": -x0, "m": -(x0 + x1) / 2, "r": -x1}[anchor[0]]
    ya = {"t": -y0, "m": -(y0 + y1) / 2, "b": -y1}[anchor[1]]
    draw.text(
        (round(x + xa), round(y + ya)),
        s,
        font=ft,
        fill=color,
        stroke_width=edge,
        stroke_fill="#051120",
    )


def background():
    tex = OUT / "angular_cut.npy"
    if not tex.exists():
        np.save(tex, terrain_texture())
    azdata = np.load(tex)
    view, mask, gray, rad = apply_terrain(azdata)
    bg = np.zeros((H, W, 3), np.uint8)
    bg[:] = (6, 17, 31)
    loc = bg[:, :1024, :]
    loc[view] = np.uint8([5, 15, 29] + rad[view, None] * [6, 13, 17])
    loc[mask] = np.uint8(np.clip(gray[mask, None] * [0.93, 0.96, 1.0], 0, 255))
    rng = np.random.default_rng(20261201)
    for u, v in rng.integers((cx - 452, cy - 450), (cx + 452, cy + 450), size=(1450, 2)):
        if view[v, u]:
            l = int(rng.uniform(34, 102))
            cv2.circle(bg, (u, v), 1, (l - 12, l, l + 8), -1, lineType=cv2.LINE_AA)
    overlay = bg.copy()
    for aa in range(0, 360, 30):
        xx, yy = polar(aa, 0)
        cv2.line(
            overlay,
            (cx, cy),
            (round(xx), round(yy)),
            (46, 72, 92) if aa % 90 else (60, 92, 111),
            1,
            cv2.LINE_AA,
        )
    for e in (30, 60):
        cv2.circle(overlay, (cx, cy), round(R * (1 - e / 90)), (61, 94, 117), 2, cv2.LINE_AA)
    loc[view] = overlay[:, :1024, :][view]
    cv2.circle(bg, (cx, cy), round(R), (81, 100, 119), 2, cv2.LINE_AA)
    cv2.circle(bg, (cx, cy), 4, (104, 156, 180), -1, cv2.LINE_AA)
    im = Image.fromarray(bg)
    draw = ImageDraw.Draw(im)
    for a, lab in zip((0, 90, 180, 270), ("北", "东", "南", "西")):
        x, y = polar(a, 6.7)
        label(draw, x, y, lab, 34, WHITE, edge=4)
    for a0, e0 in ((315, 60), (315, 30)):
        x, y = polar(a0, e0)
        label(draw, x, y, str(e0) + "°", 24, "#A0BDD3", edge=3)
    label(draw, cx, cy - 28, "天顶", 24, "#A0BDD3", edge=2)
    for b in range(3):
        xx, yy = bx[b], by[b]
        ux, uy = (xx - cx), (yy - cy)
        l = np.hypot(ux, uy)
        ux /= l
        uy /= l

        # The tip is exactly on the measured line of sight. The marker body is outside the sky.
        def xy(a1, b1, xx=xx, yy=yy, ux=ux, uy=uy):
            return (xx + ux * a1 + uy * b1, yy + uy * a1 - ux * b1)

        draw.polygon([xy(0, 0), xy(26, -15), xy(26, 15)], fill=gold, outline="#FFF3CB", width=2)
        lx, ly = xy(55, 0)
        label(draw, lx, ly, "B" + str(b + 1), 33, gold, edge=4)
    # Stable readouts. The left half contains the complete sky for every epoch.
    label(draw, 1018, 99, "沙克尔顿坑底  P1", 41, WHITE, "lm")
    label(draw, 1848, 99, "2026 年 12 月 1 日", 32, fog, "rm", False)
    draw.line((1018, 160, 1849, 160), fill="#345065", width=2)
    label(draw, 1018, 235, "可见卫星", 37, aqua, "lm")
    label(draw, 1848, 235, "UTC", 29, fog, "rm")
    label(draw, 1018, 424, "坑缘信标", 36, gold, "lm")
    label(draw, 1848, 424, "B1      B2      B3", 38, gold, "rm")
    draw.line((1018, 494, 1849, 494), fill="#345065", width=2)
    label(draw, 1018, 560, "高程精度因子  VDOP", 35, WHITE, "lm")
    label(draw, 1018, 654, "仅用卫星", 37, fog, "lm", False)
    label(draw, 1018, 752, "卫星与三座信标", 37, fog, "lm", False)
    for t in [0, 6, 12, 18, 24]:
        u = 1018 + (1848 - 1018) * t / 24
        label(draw, u, 903, f"{t:02d}", 26, "#B6C7D8", latin=True)
    draw.line((1018, 854, 1848, 854), fill="#385066", width=5)
    return np.array(im)


def positions():
    choices = np.array(
        [
            (0, -37),
            (0, 37),
            (43, 0),
            (-43, 0),
            (-35, -32),
            (35, -32),
            (35, 32),
            (-35, 32),
            (0, -57),
            (0, 57),
            (63, 0),
            (-63, 0),
            (-52, -38),
            (52, -38),
            (52, 38),
            (-52, 38),
            (-25, -60),
            (25, -60),
            (-25, 60),
            (25, 60),
            (0, -82),
            (0, 82),
            (85, 0),
            (-85, 0),
        ],
        float,
    )
    marks = np.stack([sx, sy], axis=-1)
    fixed = [[cx, cy - 18, 36, 29]]
    for b in range(3):
        v = np.array([bx[b] - cx, by[b] - cy])
        v /= np.linalg.norm(v)
        fixed.append([*(np.array([bx[b], by[b]]) + v * 55), 27, 19])
        fixed.append([*(np.array([bx[b], by[b]]) + v * 13), 19, 18])
    for aa, ee in ((315, 60), (315, 30)):
        fixed.append([*polar(aa, ee), 25.0, 15.0])
    fixed = np.array(fixed)
    result = np.full((T, 8, 2), np.nan)
    # Minimize label movement independently over every observable arc. Resolve labels against all
    # visible positions as well as earlier assigned labels by dynamic programming over the whole day.
    for j in range(8):
        for u, v in np.flatnonzero(np.diff(np.r_[False, sky[:, j], False])).reshape(-1, 2):
            n = v - u
            pts = marks[u:v, j, None, :] + choices[None, :, :]
            diff = np.abs(pts[:, :, None, :] - marks[u:v, None, :, :])
            blocked = (((diff[:, :, :, 0] < 37) & (diff[:, :, :, 1] < 29)) & sky[u:v, None, :]).any(
                -1
            )
            delta = np.abs(pts[:, :, None, :] - result[u:v, None, :, :])
            blocked |= ((delta[:, :, :, 0] < 52) & (delta[:, :, :, 1] < 39)).any(-1)
            dd = np.abs(pts[:, :, None, :] - fixed[None, None, :, :2])
            blocked |= (
                (dd[:, :, :, 0] < fixed[:, 2] + 25) & (dd[:, :, :, 1] < fixed[:, 3] + 18)
            ).any(-1)
            rat = np.linalg.norm(pts - np.array([cx, cy]), axis=-1)
            blocked |= rat > 380
            assert np.all((~blocked).any(-1)), (j, u, np.flatnonzero(blocked.all(-1)))
            length = np.linalg.norm(choices, axis=-1)
            pen = 0.001 * (length - 37) + np.maximum(rat - 328, 0) * 0.006 + blocked * 1.0e8
            costs = np.empty_like(pen)
            costs[0] = pen[0]
            trans = np.linalg.norm(choices[:, None] - choices[None, :], axis=2)
            trans = (trans > 0) * 4 + trans * 0.035
            memo = np.zeros_like(pen, int)
            for k in range(1, n):
                q = costs[k - 1, :, None] + trans
                memo[k] = q.argmin(axis=0)
                costs[k] = pen[k] + q.min(0)
            way = np.empty(n, dtype=int)
            way[-1] = costs[-1].argmin()
            for k in range(n - 1, 0, -1):
                way[k - 1] = memo[k, way[k]]
            assert not blocked[np.arange(n), way].any()
            result[u:v, j] = pts[np.arange(n), way]
    assert np.array_equal(np.isfinite(result).all(axis=2), sky)
    return result


xy = positions()
bg = background()

dop0 = df.sat_V.values[:T]
dop3 = df.rim3_V.values[:T]


def frame(k):
    img = bg.copy()
    satellite_ids = np.flatnonzero(sky[k])
    for j in satellite_ids:
        points = np.stack([sx[:, j], sy[:, j]], axis=-1)
        sl = np.arange(max(0, k - 52), k + 1)
        jj = sl[sky[sl, j]]
        if len(jj) > 1:
            jj = jj[np.flatnonzero(np.r_[True, np.diff(jj) > 1])[-1] :]
            for num, subset in enumerate(np.array_split(jj, 5)):
                if not len(subset):
                    continue
                if subset[0] > jj[0]:
                    subset = np.r_[subset[0] - 1, subset]
                cv2.polylines(
                    img,
                    [np.int32(points[subset, :] * 16)],
                    False,
                    tuple(map(int, np.array([13, 62, 75]) + num * np.array([8, 30, 24]))),
                    3,
                    cv2.LINE_AA,
                    4,
                )
        xx, yy = xy[k, j]
        x = sx[k, j]
        y = sy[k, j]
        dx = xx - x
        dy = yy - y
        length = np.hypot(dx, dy)
        if length > 50:
            cv2.line(
                img,
                (round(x), round(y)),
                (round(xx - dx / length * 22), round(yy - dy / length * 22)),
                (113, 215, 207),
                2,
                cv2.LINE_AA,
            )
    for j in satellite_ids:
        a0, b0 = round(sx[k, j] * 16), round(sy[k, j] * 16)
        rr, white = 10, 12
        if np.hypot(sx[k, j] - bx, sy[k, j] - by).min() < 25:
            rr, white = 8, 10
        cv2.circle(img, (a0, b0), (white + 1) * 16, (3, 24, 38), -1, cv2.LINE_AA, 4)
        cv2.circle(img, (a0, b0), white * 16, (225, 255, 253), -1, cv2.LINE_AA, 4)
        cv2.circle(img, (a0, b0), (rr - 1) * 16, (51, 233, 207), -1, cv2.LINE_AA, 4)
    pl = Image.fromarray(img)
    dr = ImageDraw.Draw(pl)
    for j in satellite_ids:
        xx, yy = xy[k, j]
        label(dr, xx, yy, "S" + str(j + 1), 31, "#89F8E9", edge=3)
    label(dr, 1221, 235, str(len(satellite_ids)), 70, aqua, "lm")
    label(dr, 1282, 240, "/ 8", 40, fog, "lm")
    label(dr, 1764, 236, f"{k // 60:02d}:{k % 60:02d}", 59, WHITE, "rm")
    for j in range(8):
        u = 1046 + (1818 - 1046) / 7 * j
        label(dr, u, 336, "S" + str(j + 1), 41, aqua if sky[k, j] else "#536375", "mm")
    label(dr, 1848, 651, f"{dop0[k]:,.2f}", 62, "#FFC176", "rm")
    label(dr, 1848, 750, f"{dop3[k]:.2f}", 62, aqua, "rm")
    u = 1018 + (1848 - 1018) * k / 1440
    dr.line((1018, 854, u, 854), fill=aqua, width=5)
    dr.ellipse((u - 10, 844, u + 10, 864), fill=WHITE)
    return pl


def verify():
    # Recompute the design matrix and VDOP by SVD directly from the directions plotted in the movie.
    ang = np.deg2rad(az)
    elev = np.deg2rad(el)
    D = np.stack(
        [
            -np.cos(elev) * np.sin(ang),
            -np.cos(elev) * np.cos(ang),
            -np.sin(elev),
            np.ones_like(elev),
        ],
        axis=-1,
    )
    allb = np.asarray(g.beacon_rows(g.beacons3))
    vals = []
    for j in range(T):
        X = D[j, sky[j]]
        v0 = np.linalg.norm(np.linalg.pinv(X)[2, :])
        v3 = np.linalg.norm(np.linalg.pinv(np.vstack([X, allb]))[2, :])
        pair_dist = np.hypot(
            sx[j, sky[j], None] - sx[j, sky[j]], sy[j, sky[j], None] - sy[j, sky[j]]
        )
        assert np.min(pair_dist[np.triu_indices(len(X), k=1)]) > 25
        assert np.isclose(v0, dop0[j], rtol=1.0e-7) and np.isclose(v3, dop3[j], rtol=1.0e-7)
        assert f"{v0:.2f}" == f"{dop0[j]:.2f}" and f"{v3:.2f}" == f"{dop3[j]:.2f}"
        vals.append(
            {
                "minute": j,
                "UTC": f"{j // 60:02d}:{j % 60:02d}",
                "count": int(sky[j].sum()),
                "visible": " ".join("S" + str(v + 1) for v in np.flatnonzero(sky[j])),
                "sat_V": v0,
                "rim3_V": v3,
            }
        )
    pd.DataFrame(vals).to_csv(OUT / "sky_audit.csv", index=False, float_format="%.10g")
    assert len(vals) == 1440
    print("Verified IDs, counts and displayed VDOP at all 1440 epochs", flush=True)


def save_movie():
    cmd = [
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
        "30",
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
        str(OUT / "sky.mp4"),
    ]
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    counter = 0
    for k in range(T):
        if k in holds:
            print("Hold at", k, "frame", counter, flush=True)
        if k % 300 == 0:
            print(k, "of 1440", flush=True)
        px = frame(k).tobytes()
        for _ in range(1 + holds.get(k, 0)):
            pipe.stdin.write(px)
            counter += 1
    pipe.stdin.close()
    assert pipe.wait() == 0 and counter == 1800
    print("Encoded", counter, flush=True)


if __name__ == "__main__":
    verify()
    if len(sys.argv) == 1:
        for k in [0, 9, 266, 289, 720, 900, 1005, 1278, 1439]:
            frame(k).save(OUT / f"sky{k}.png")
    elif "render" in sys.argv:
        save_movie()
