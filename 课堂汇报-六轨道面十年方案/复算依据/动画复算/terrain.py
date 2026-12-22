"""Terrain animation from the campus project LOLA grid, resampled in the P1 ENU frame.
This is a rotating real 3-D mesh, with a fixed, illustrative relief light and an orthographic camera.
"""

import functools
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import moderngl as gl
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

SIM = Path(os.getenv("SIM", Path(__file__).resolve().parents[3] / "月面局部导航仿真")).resolve()
sys.path.insert(0, str(SIM / "scripts"))
import site_geometry as g

OUT = Path("results")
W = 1400
H = 1120
hz = 30
nfr = hz * 32
DEM = Path(os.getenv("LOLA20", "LDEM_875S_20M.IMG"))
if not DEM.is_file():
    raise FileNotFoundError("Set LOLA20 to the full LDEM_875S_20M.IMG file.")
M = np.memmap(DEM, dtype="<i2", mode="r", shape=(7584, 7584))
assert np.array_equal(g.DEM, M[int(g.ROW0) : int(g.ROW0) + g.nr, int(g.COL0) : int(g.COL0) + g.nc])
WHITE = "#F3F9FF"
aqua = "#63F5E3"
gold = "#FFCC68"
dark = "#081525"
heli = "#FF8471"
font_path = "C:/Windows/Fonts/msyhbd.ttc"


@functools.cache
def ft(sz):
    return ImageFont.truetype(font_path, sz)


def label(d, x, y, t, sz=36, col=WHITE, l="m", edge=5):
    font = ft(sz)
    b = d.textbbox((0, 0), t, font=font)
    x -= b[0] if l == "l" else b[2] if l == "r" else (b[0] + b[2]) / 2
    y -= (b[1] + b[3]) / 2
    d.text((round(x), round(y)), t, font=font, fill=col, stroke_width=edge, stroke_fill=dark)


def mesh():
    # Form unit directions u + e/R*east + n/R*north. Convert to polar stereographic coordinates.
    u = g.up
    e = g.east
    n = g.north
    R = g.R_MOON
    P = 0.025
    N = 2721
    xs = (np.arange(N) - N // 2) * P
    ys = xs
    data = np.empty((N, N, 3), np.float32)

    for i in range(0, N, 160):
        xx = xs[None, :] / R
        yy = ys[i : i + 160, None] / R
        norm = 1 / np.sqrt(1 + xx**2 + yy**2)

        def v(k, xx=xx, yy=yy, norm=norm):
            return (u[k] + xx * e[k] + yy * n[k]) * norm

        kk = 2 * R / (1 - v(2))
        x = kk * v(1)
        y = kk * v(0)
        rg = g.OFF - y / g.PIX_KM
        cg = g.OFF + x / g.PIX_KM
        alt = map_coordinates(M, [rg, cg], order=1, output=np.float32) * 0.0005
        fac = (R + alt) * norm
        data[i : i + 160, :, 0] = xx * fac
        data[i : i + 160, :, 1] = yy * fac
        data[i : i + 160, :, 2] = fac - (R + float(g.USER_H))
    ht = data[:, :, 2]
    print("height above P1", ht.min(), ht.max(), "km")
    # Normals at different physical length scales avoid single-pixel spikes dominating shading.
    y, x = np.gradient(gaussian_filter(ht, 0.67), P)
    a = gaussian_filter(ht, 2)
    b = gaussian_filter(ht, 8)
    c = gaussian_filter(ht, 28)
    d = gaussian_filter(ht, 65)
    diff = (-0.72 * x - 0.54 * y + 0.436) / np.sqrt(1 + x * x + y * y)
    contrast = (ht - a) * 2.4 + (a - b) * 0.78 + (b - c) * 0.26 + (c - d) * 0.055
    value = 0.344 + diff * 0.515 + contrast
    value -= np.clip(1.0 - ht / 3.8, 0, 1) * 0.125
    value = np.clip(value, 0.136, 0.944).astype("f4")
    print("preparing terrain mesh", flush=True)
    # P1 terrain and beacon heights are checked independently in local Cartesian coordinates.
    sites = [[0.0, 0.0, 0.002]]
    for site in g.beacons3:
        az, el, dist = np.deg2rad(site["az"]), np.deg2rad(site["el"]), site["dist_km"]
        x, y, z = dist * np.sin(az), dist * np.cos(az), dist * np.tan(el)
        sites.append([x, y, z + 0.005])
        h = map_coordinates(ht, [[N // 2 + y / P], [N // 2 + x / P]], order=1)[0]
        print("check sampled vs. beacon ground elevation", round(h, 4), round(z, 4))
        assert abs(z - h) < 0.025
    ctx = gl.create_standalone_context()
    print(ctx.info["GL_RENDERER"], flush=True)
    # 3-D vertices on a 25 metre grid, indexed with degenerate strip boundaries.
    stride = 2
    arr = np.dstack([data[::stride, ::stride], value[::stride, ::stride]])
    N = arr.shape[0]
    inds = np.zeros((N - 1, N * 2 + 2), dtype="u4")
    base = np.arange(N - 1)[:, None] * N + np.arange(N)[None, :]
    inds[:, 1:-1:2] = base
    inds[:, 2:-1:2] = base + N
    inds[:, 0] = inds[:, 1]
    inds[:, -1] = inds[:, -2]
    program = ctx.program(
        vertex_shader="""#version 330
    in vec3 pt; in float gray; uniform mat3 rot; uniform vec3 target; uniform vec3 scalevect;
    out float val;
    void main(){ gl_Position = vec4((rot*(pt-target))*scalevect,1.); val = gray; }
    """,
        fragment_shader="""#version 330
    in float val; out vec4 color;
    void main(){ vec2 uv=(gl_FragCoord.xy/vec2(1400.,1120.)-vec2(.5)) * 2.;
    float v=clamp(.91*val+.026,.035,1.);
    vec3 col=vec3(.92*v,.939*v,.967*v)+vec3(.009,.019,.030);
    float w=smoothstep(.29,1.6,dot(uv,uv));
    float y=smoothstep(.68,1.26,abs(uv.y));
    color=vec4(mix(col,vec3(.022,.061,.111),max(w*.95,y*.8)),1.); }
    """,
    )
    vbo = ctx.buffer(arr.astype("f4").tobytes())
    ibo = ctx.buffer(inds.tobytes())
    batch = ctx.vertex_array(program, [(vbo, "3f 1f", "pt", "gray")], ibo)
    fbo = ctx.simple_framebuffer((W, H), components=3, samples=4)
    flat = ctx.simple_framebuffer((W, H), components=3)
    ctx.enable(gl.DEPTH_TEST)
    return ctx, batch, fbo, flat, program, np.array(sites)


ctx, batch, fbo, flat, pr, sites = mesh()


def view(k):
    t = 2 * np.pi * k / nfr
    # Camera moves around the rock bowl. Height and optical footprint vary smoothly and periodically.
    az = t
    el = np.radians(53 - 9 * np.sin(t) + 7 * np.cos(2 * t))
    co, si = np.cos(az), np.sin(az)
    se, ce = np.sin(el), np.cos(el)
    R = np.array([[co, -si, 0], [si * se, co * se, ce], [si * ce, co * ce, -se]])
    target = np.array([0, 0, 3.75])
    size = 16.55 + 0.46 * np.cos(2 * t)
    scale = 1 / np.array([size, size * H / W, 80.0])
    pts = (sites - target) @ R.T * scale
    pix = (1.0 + pts[:, :2] * [1, -1]) * [W / 2, H / 2]
    return R, target, scale, pix


def mark(d, x, y, site):
    if site:
        p = [(x - 21, y - 4), (x + 21, y - 4), (x, y - 39)]
        d.polygon(p, fill=gold, outline=dark, width=3)
        d.line([x, y - 6, x, y + 1], fill=dark, width=5)
        d.ellipse((x - 4, y - 3, x + 4, y + 5), fill=WHITE)
    else:
        d.ellipse((x - 15, y - 15, x + 15, y + 15), fill=heli, outline=dark, width=4)
        d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=WHITE)


def frame(k, verbose=False):
    R, target, scale, pix = view(k)
    pr["rot"].write(R.T.astype("f4").tobytes())
    pr["scalevect"].value = tuple(scale)
    pr["target"].value = tuple(target)
    fbo.use()
    fbo.clear(0.05, 0.09, 0.12, 1.0)
    batch.render(gl.TRIANGLE_STRIP)
    ctx.copy_framebuffer(flat, fbo)
    img = np.frombuffer(flat.read(alignment=1), dtype=np.uint8).reshape(H, W, 3)[::-1].copy()
    idx = np.rint(pix * 16).astype(int)
    for b in idx[1:]:
        cv2.line(img, idx[0], b, (9, 48, 59), 9, cv2.LINE_AA, 4)
        cv2.line(img, idx[0], b, (85, 246, 215), 5, cv2.LINE_AA, 4)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for j, (x, y) in enumerate(pix):
        mark(d, x, y, j)
        if j:
            # Always place labels outboard from each station to keep the centre of the terrain readable.
            dx, dy = np.array([x, y]) - pix[0]
            length = np.hypot(dx, dy)
            xp = x + dx / length * 60
            yp = y + dy / length * 69 - 18
            label(d, xp, yp, "B" + str(j), 44, gold)
        else:
            aa = np.arctan2(pix[2:, 1] - y, pix[2:, 0] - x)
            theta = aa[0] + ((aa[1] - aa[0]) % (2 * np.pi)) / 2
            label(d, x + 69 * np.cos(theta), y + 69 * np.sin(theta), "P1", 42, WHITE)
    mark(d, 61, 90, True)
    label(d, 101, 71, "坑缘信标", 35, gold, "l")
    mark(d, 61, 135, False)
    label(d, 101, 136, "坑底接收机", 35, WHITE, "l")
    ux = -R[0, 1]
    uy = R[1, 1]
    uv = np.hypot(ux, uy)
    nx = -ux / uv
    ny = -uy / uv
    cx = W - 106
    cy = 105
    tip = (cx + nx * 43, cy + ny * 43)
    a = (cx - nx * 29 + ny * 15, cy - ny * 29 - nx * 15)
    b = (cx - nx * 29 - ny * 15, cy - ny * 29 + nx * 15)
    d.polygon([tip, a, (cx - nx * 12, cy - ny * 12), b], fill=WHITE, outline=dark, width=3)
    label(d, cx + nx * 63, cy + ny * 63, "北", 31, WHITE, "m", 4)
    w = 5 * W / 2 * scale[0]
    y = H - 52
    d.line([(51, y - 16), (51, y), (51 + w, y), (51 + w, y - 16)], fill=WHITE, width=5)
    label(d, 51 + w / 2, y - 38, "5 km", 30, WHITE)
    if verbose:
        print(k, pix.round().astype(int).tolist())
    return im


def check_movie():
    limits = []
    for k in range(nfr):
        pts = view(k)[3]
        for p in pts[1:]:
            dx, dy = p - pts[0]
            l = np.hypot(dx, dy)
            x = p[0] + dx / l * 60
            y = p[1] + dy / l * 69 - 18
            limits.append([x, y])
            assert (
                49 < x < W - 49
                and 38 < y < H - 38
                and (x > 339 or y > 202)
                and (x < 1160 or y > 214)
                and (x > 335 or y < H - 175)
            ), (k, x, y)
    print("all marker centers within", np.min(limits, axis=0), "and", np.max(limits, axis=0))


def movie():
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
        str(hz),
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
        "-preset",
        "medium",
        "-crf",
        "19",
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
        str(OUT / "beacons.mp4"),
    ]
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    start = time.time()
    for k in range(nfr):
        if k % 150 == 0:
            print(k, "frames", round(time.time() - start, 2), "s", flush=True)
        pipe.stdin.write(frame(k).tobytes())
    pipe.stdin.close()
    assert pipe.wait() == 0
    print("rendered", nfr, "frames")


if __name__ == "__main__":
    check_movie()
    frame(0).save(OUT / "terrain0.png")
    if "render" in sys.argv:
        movie()
    else:
        for k in [0, 100, 240, 360, 520, 720, 840]:
            frame(k, True).save(OUT / f"terrain{k}.png")
