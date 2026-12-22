# -*- coding: utf-8 -*-
"""Generate lunar constellation visualization figures from GMAT simulation outputs."""
import os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
RES = os.path.join(ROOT, 'results')
FIG = os.path.join(ROOT, 'figures')
os.makedirs(FIG, exist_ok=True)

R_Moon = 1737.4
pos_file = os.path.join(DATA, 'elfo8_moonfixed_60s_ep1.txt')
df = pd.read_csv(pos_file, sep=r'\s+')
t = df.iloc[:, 0].to_numpy()
pos = df.iloc[:, 1:].to_numpy().reshape(len(df), 8, 3)

COLORS = ['#2EC4B6', '#3FA7D6', '#7B6CF6', '#E85D75',
          '#F2B84B', '#FF8C42', '#B5E550', '#E76F51']
PLANE_COLORS = ['#2EC4B6', '#F2B84B']

# ============================================================
# Fig 1: Constellation geometry (3D inertial + 2D orbital plane)
# ============================================================
from matplotlib.lines import Line2D
MU = 4902.800066
A = 9750.0; ECC = 0.8; INC = 63.2; AOP = 90.0
P_SEMI = A * (1 - ECC ** 2)

def solve_kepler(M, e):
    E = M
    for _ in range(40):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E

def nu_to_xyz(nu, r, raan_deg):
    i = np.radians(INC); w = np.radians(AOP); Om = np.radians(raan_deg)
    u = w + nu
    x = r * (np.cos(Om) * np.cos(u) - np.sin(Om) * np.sin(u) * np.cos(i))
    y = r * (np.sin(Om) * np.cos(u) + np.cos(Om) * np.sin(u) * np.cos(i))
    z = r * np.sin(u) * np.sin(i)
    return np.stack([x, y, z], axis=-1)

def orbit_xyz_M(M_deg, raan_deg):
    M = np.radians(np.asarray(M_deg))
    E = solve_kepler(M, ECC)
    nu = 2 * np.arctan2(np.sqrt(1 + ECC) * np.sin(E / 2), np.sqrt(1 - ECC) * np.cos(E / 2))
    r = A * (1 - ECC * np.cos(E))
    return nu_to_xyz(nu, r, raan_deg)

M_PHASES = [[0.0, 90.0, 180.0, 270.0], [45.0, 135.0, 225.0, 315.0]]
A_COL, B_COL = '#1C6E7D', '#D99A1B'

fig = plt.figure(figsize=(14.2, 7.4), dpi=220)
fig.patch.set_facecolor('white')

# ---------- 左：三维月心惯性系 ----------
ax = fig.add_subplot(1, 2, 1, projection='3d')
ax.set_facecolor('white')
u = np.linspace(0, 2 * np.pi, 80); v = np.linspace(0, np.pi, 40)
X = R_Moon * np.outer(np.cos(u), np.sin(v))
Y = R_Moon * np.outer(np.sin(u), np.sin(v))
Z = R_Moon * np.outer(np.ones_like(u), np.cos(v))
rr = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
light = np.array([0.34, -0.5, 0.8]); light = light / np.linalg.norm(light)
shade = np.clip((X / rr) * light[0] + (Y / rr) * light[1] + (Z / rr) * light[2], 0.0, 1.0)
base = np.array(matplotlib.colors.to_rgb('#aeb4bb'))
fc = np.empty(X.shape + (4,))
fc[..., :3] = base[None, None, :] * (0.45 + 0.55 * shade[..., None])
fc[..., 3] = 1.0
ax.plot_surface(X, Y, Z, facecolors=fc, rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False)

nu_all = np.linspace(0, 2 * np.pi, 721)
r_all = P_SEMI / (1 + ECC * np.cos(nu_all))
for raan, col in [(0.0, A_COL), (60.0, B_COL)]:
    xyz = nu_to_xyz(nu_all, r_all, raan)
    ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color=col, lw=2.0, alpha=0.95)

for pi, raan in enumerate([0.0, 60.0]):
    col = A_COL if pi == 0 else B_COL
    for j, M0 in enumerate(M_PHASES[pi]):
        k = pi * 4 + j + 1
        xyz = orbit_xyz_M(M0, raan)
        ax.scatter(xyz[0], xyz[1], xyz[2], s=55, color=col, edgecolors='white', linewidths=0.9, depthshade=False, zorder=12)
        dz = 1300
        if k == 4: dz = 2800
        if k == 6: dz = -200
        ax.text(xyz[0], xyz[1], xyz[2] + dz, f'S{k}', color=col, fontsize=9, ha='center', fontweight='bold',
                bbox=dict(facecolor='white', edgecolor='none', pad=0.4))

ax.scatter(0, 0, -R_Moon, s=60, color='#C0392B', marker='v', depthshade=False, zorder=15)
ax.text(0, 0, -R_Moon - 4200, '南极', color='#C0392B', fontsize=9.2, ha='center', va='top',
        bbox=dict(facecolor='white', edgecolor='none', pad=0.4))
ax.plot([0, 0], [0, 0], [-R_Moon * 1.6, R_Moon * 1.6], color='#C0392B', lw=0.8, ls='--', alpha=0.55)

handles = [Line2D([0], [0], color=A_COL, lw=2.2, label='轨道面 A（S1–S4）'),
           Line2D([0], [0], color=B_COL, lw=2.2, label='轨道面 B（S5–S8）'),
           Line2D([0], [0], marker='o', color='none', markerfacecolor='#5B6770', markeredgecolor='white', markersize=7, label='t=0 卫星位置'),
           Line2D([0], [0], marker='v', color='none', markerfacecolor='#C0392B', markersize=8, label='南极点')]
leg = ax.legend(handles=handles, loc='upper left', frameon=True, fontsize=8.3)
leg.get_frame().set_facecolor('white'); leg.get_frame().set_edgecolor('#D5DDE2')

ax.set_title('三维视图：两条轨道面（月心惯性系，t = 0 快照）', color='#0B1D2E', fontsize=12.5, pad=10)
ax.set_xlabel('x (km)', color='#5B6770', labelpad=4)
ax.set_ylabel('y (km)', color='#5B6770', labelpad=4)
ax.set_zlabel('z (km)', color='#5B6770', labelpad=4)
lim = 18500
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-18500, 5500)
ax.set_box_aspect((37000, 37000, 24000), zoom=1.18)
ax.tick_params(colors='#5B6770', labelsize=6.5)
for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
    pane.fill = False; pane.set_edgecolor('#D5DDE2')
ax.grid(False)
ax.view_init(elev=18, azim=-55)

# ---------- 右：单个轨道面内的二维几何 ----------
ax2 = fig.add_subplot(1, 2, 2)
ax2.set_facecolor('white')
# 用真近点角参数化：u = AOP + nu，横轴取节点方向 = x；位置相对月心
nu = np.linspace(0, 2 * np.pi, 1000)
r = P_SEMI / (1 + ECC * np.cos(nu))
u_ang = np.radians(AOP) + nu
xp = r * np.cos(u_ang); yp = r * np.sin(u_ang)
ax2.plot(xp, yp, color=A_COL, lw=2.2)
# Moon circle (true radius 1737.4 km)
th = np.linspace(0, 2 * np.pi, 200)
ax2.fill(R_Moon * np.cos(th), R_Moon * np.sin(th), color='#B8BEC6', zorder=3)
ax2.text(0, -R_Moon - 1300, '月球', ha='center', va='top', fontsize=9, color='#14213D')
# 4 satellites of plane A
for j, M0 in enumerate(M_PHASES[0]):
    E = solve_kepler(np.radians(M0), ECC)
    nuj = 2 * np.arctan2(np.sqrt(1 + ECC) * np.sin(E / 2), np.sqrt(1 - ECC) * np.cos(E / 2))
    rj = A * (1 - ECC * np.cos(E))
    uj = np.radians(AOP) + nuj
    ax2.scatter(rj * np.cos(uj), rj * np.sin(uj), s=70, color=A_COL, edgecolors='white', linewidths=1.0, zorder=6)
    offsets = [(1000, 900), (-1500, 300), (1100, 800), (1200, 300)]
    dx, dy = offsets[j]
    ax2.text(rj * np.cos(uj) + dx, rj * np.sin(uj) + dy, f'S{j+1}', fontsize=10, color=A_COL, fontweight='bold',
             bbox=dict(facecolor='white', edgecolor='none', pad=0.3))
ax2.annotate('近月点 213 km', xy=(0, A * (1 - ECC)), xytext=(-7800, 12800),
             fontsize=9, color='#14213D', arrowprops=dict(arrowstyle='->', color='#5B6770', lw=0.9))
ax2.annotate('远月点 15,813 km\n（南极上空滞留）', xy=(0, -A * (1 + ECC)), xytext=(-17800, -2500),
             fontsize=9, color='#14213D', ha='left', arrowprops=dict(arrowstyle='->', color='#5B6770', lw=0.9))
ax2.text(-15500, 15800, '轨道面 A 内：4 星同轨，仅平近点角间隔 90°\n轨道面 B 由 A 绕 z 轴转 RAAN = 60° 得到',
         fontsize=8.8, color='#5B6770', va='top')
ax2.plot([0, A], [0, 0], color='#8A9AA6', lw=0.9, ls=':')
ax2.text(A / 2, 600, 'a = 9750 km', ha='center', fontsize=8.5, color='#5B6770')
ax2.set_aspect('equal'); ax2.set_xlim(-18000, 18000); ax2.set_ylim(-18500, 18000)
ax2.set_xlabel('节点方向 x′ (km)', fontsize=9, color='#5B6770')
ax2.set_ylabel('轨道面内 y′ (km)', fontsize=9, color='#5B6770')
ax2.tick_params(labelsize=7, colors='#5B6770')
ax2.grid(color='#E3E8ED', lw=0.6)
for sp in ax2.spines.values():
    sp.set_color('#D5DDE2')
ax2.set_title('二维视图：单个 ELFO 轨道面内的几何（以轨道面 A 为例）', color='#0B1D2E', fontsize=12.5, pad=10)

fig.suptitle('8 星 24 h 月球 ELFO 局部导航星座：a = 9750 km, e = 0.8, i = 63.2°, T = 24 h', color='#0B1D2E', fontsize=15, y=0.985)
fig.text(0.5, 0.012, '说明：右图为轨道面内真实比例几何；两轨道面 RAAN 相差 60°；同面 4 星均位于同一闭合椭圆上，仅相位不同。',
         ha='center', color='#5B6770', fontsize=8.8)
fig.subplots_adjust(left=0.03, right=0.985, top=0.88, bottom=0.11, wspace=0.10)
fig.savefig(os.path.join(FIG, 'fig1b_elfo_constellation_2panel.png'), facecolor='white')
plt.close(fig)

# ============================================================
# Fig 1 (standalone): optimized 3D constellation overview
# ============================================================
fig = plt.figure(figsize=(10.0, 8.0), dpi=220)
fig.patch.set_facecolor('white')
ax = fig.add_axes([0.02, 0.08, 0.96, 0.82], projection='3d')
ax.set_facecolor('white')

u = np.linspace(0, 2 * np.pi, 80); v = np.linspace(0, np.pi, 40)
X = R_Moon * np.outer(np.cos(u), np.sin(v))
Y = R_Moon * np.outer(np.sin(u), np.sin(v))
Z = R_Moon * np.outer(np.ones_like(u), np.cos(v))
rr = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
light = np.array([0.34, -0.5, 0.8]); light = light / np.linalg.norm(light)
shade = np.clip((X / rr) * light[0] + (Y / rr) * light[1] + (Z / rr) * light[2], 0.0, 1.0)
base = np.array(matplotlib.colors.to_rgb('#aeb4bb'))
fc = np.empty(X.shape + (4,))
fc[..., :3] = base[None, None, :] * (0.45 + 0.55 * shade[..., None])
fc[..., 3] = 1.0
ax.plot_surface(X, Y, Z, facecolors=fc, rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False)

nu_all = np.linspace(0, 2 * np.pi, 721)
r_all = P_SEMI / (1 + ECC * np.cos(nu_all))
for raan, col in [(0.0, A_COL), (60.0, B_COL)]:
    xyz = nu_to_xyz(nu_all, r_all, raan)
    ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color=col, lw=2.2, alpha=0.95)

dz_map = {1: 1300, 2: 1300, 3: 1300, 4: 2000, 5: 1300, 6: 900, 7: 1300, 8: 1300}
for pi, raan in enumerate([0.0, 60.0]):
    col = A_COL if pi == 0 else B_COL
    for j, M0 in enumerate(M_PHASES[pi]):
        k = pi * 4 + j + 1
        xyz = orbit_xyz_M(M0, raan)
        ax.scatter(xyz[0], xyz[1], xyz[2], s=62, color=col, edgecolors='white', linewidths=0.9, depthshade=False, zorder=12)
        ax.text(xyz[0], xyz[1], xyz[2] + dz_map[k], f'S{k}', color=col, fontsize=10.5, ha='center', fontweight='bold',
                bbox=dict(facecolor='white', edgecolor='none', pad=0.35))

ax.scatter(0, 0, -R_Moon, s=68, color='#C0392B', marker='v', depthshade=False, zorder=15)
ax.text(0, 0, -R_Moon - 3600, '南极', color='#C0392B', fontsize=10, ha='center', va='top',
        bbox=dict(facecolor='white', edgecolor='none', pad=0.4))

handles = [Line2D([0], [0], color=A_COL, lw=2.4, label='轨道面 A（S1–S4）'),
           Line2D([0], [0], color=B_COL, lw=2.4, label='轨道面 B（S5–S8）'),
           Line2D([0], [0], marker='o', color='none', markerfacecolor='#5B6770', markeredgecolor='white', markersize=8, label='t = 0 卫星'),
           Line2D([0], [0], marker='v', color='none', markerfacecolor='#C0392B', markersize=9, label='南极点')]
leg = ax.legend(handles=handles, loc='upper left', frameon=True, fontsize=9.5)
leg.get_frame().set_facecolor('white'); leg.get_frame().set_edgecolor('#D5DDE2')

ax.set_title('8 星 24 h 月球 ELFO 局部导航星座（月心惯性系，t = 0 快照）', color='#0B1D2E', fontsize=16, pad=12)
ax.set_xlabel('x (km)', color='#5B6770', labelpad=7)
ax.set_ylabel('y (km)', color='#5B6770', labelpad=7)
ax.set_zlabel('z (km)', color='#5B6770', labelpad=7)
lim = 18500
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-18500, 5500)
ax.set_box_aspect((37000, 37000, 24000), zoom=1.12)
ax.tick_params(colors='#5B6770', labelsize=7.5)
for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
    pane.fill = False; pane.set_edgecolor('#D5DDE2')
ax.grid(False)
ax.view_init(elev=17, azim=-56)

fig.text(0.5, 0.035, 'a = 9750 km，e = 0.8，i = 63.2°，T = 24 h；远月点约 1.58 万 km（南极上空滞留），近月点约 213 km',
         ha='center', color='#5B6770', fontsize=9.3)
fig.text(0.5, 0.012, '两轨道面 RAAN 相差 60°；同轨 4 星平近点角间隔 90°；所有卫星均位于所属闭合椭圆上（图中为 t = 0 位置）',
         ha='center', color='#5B6770', fontsize=9.0)
fig.savefig(os.path.join(FIG, 'fig1_elfo_constellation_3d.png'), facecolor='white')
plt.close(fig)

# ============================================================
# Fig 2: Skyplot at Shackleton crater floor with real DEM horizon
# ============================================================
def local_basis(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    return up, east, north

user_lat, user_lon, user_h = -89.6601, 129.1721, -2.765
up, east, north = local_basis(user_lat, user_lon)
user_pos = (R_Moon + user_h) * up
azs = np.zeros((len(df), 8)); els = np.zeros((len(df), 8))
for i in range(8):
    rho = pos[:, i, :] - user_pos
    d = np.linalg.norm(rho, axis=1)
    u = rho / d[:, None]
    azs[:, i] = np.degrees(np.arctan2(u @ east, u @ north)) % 360.0
    els[:, i] = np.degrees(np.arcsin(np.clip(u @ up, -1, 1)))

hor = pd.read_csv(os.path.join(RES, 'horizon_profile.csv'))
h_az = hor['az_deg'].to_numpy()
h_el = hor['horizon_deg'].to_numpy()
# circular interpolate
az_ext = np.r_[h_az - 360, h_az, h_az + 360]
el_ext = np.r_[h_el, h_el, h_el]

fig = plt.figure(figsize=(9.6, 8.4), dpi=220)
fig.patch.set_facecolor('white')
ax = fig.add_subplot(111, polar=True)
ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)
ax.set_facecolor('white')
# blocked region: r = 90-el, blocked where el < horizon -> r > 90-horizon
th = np.radians(h_az); edge = 90.0 - h_el
th_closed = np.r_[th, th[0]]; edge_closed = np.r_[edge, edge[0]]
ax.fill_between(th_closed, edge_closed, 90.0, color='#4A5560', alpha=0.82, zorder=1)
ax.plot(th_closed, edge_closed, color='#1F2933', lw=1.7, zorder=4)

for i in range(8):
    az = azs[:, i]; el = els[:, i]
    vis = el > np.interp(az, az_ext, el_ext)
    azv, rv = az[vis], 90.0 - el[vis]
    # split visible segments so wrap-around doesn't draw straight lines
    if len(azv) > 0:
        seg = np.where(np.diff(azv) > 180)[0] + 1
        for a_seg, r_seg in zip(np.split(azv, seg), np.split(rv, seg)):
            if len(a_seg) > 1:
                ax.plot(np.radians(a_seg), r_seg, color=COLORS[i], lw=2.0, alpha=0.95, zorder=3)
    # starting point at t=0 if visible
    if vis[0]:
        ax.scatter(np.radians(az[0]), 90.0 - el[0], s=42, color=COLORS[i],
                   edgecolors='white', linewidths=0.8, zorder=7)
        ax.annotate(f'S{i+1}', (np.radians(az[0]), 90.0 - el[0]), xytext=(5, 5),
                    textcoords='offset points', fontsize=8.5, color=COLORS[i], fontweight='bold')

# beacons from summary
beacons = []
with open(os.path.join(RES, 'summary.txt'), encoding='utf-8') as f:
    for line in f:
        m = re.search(r'\[3信标\] az ([\d.]+) el ([\d.]+)', line)
        if m:
            beacons.append((float(m.group(1)), float(m.group(2))))
for k, (ba, be) in enumerate(beacons):
    ax.scatter(np.radians(ba), 90.0 - be, s=110, marker='^', color='#D62828',
               edgecolors='white', linewidths=0.9, zorder=9)
    ax.annotate(f'B{k+1}', (np.radians(ba), 90.0 - be), xytext=(6, -12),
                textcoords='offset points', fontsize=9, color='#D62828', fontweight='bold', zorder=10)

ax.set_ylim(0, 90)
ax.set_yticks([0, 30, 60, 90])
ax.set_yticklabels(['90°', '60°', '30°', '0°'], fontsize=8, color='#5B6770')
ax.set_rlabel_position(200)
ax.set_thetagrids(np.arange(0, 360, 45), labels=['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'], fontsize=9)
ax.grid(color='#CBD5DF', lw=0.8)
ax.spines['polar'].set_color('#B8C4CE')
ax.set_title('沙克尔顿坑底天空图：24 h 卫星可见弧段与真实地形遮挡', fontsize=14, pad=20)
ax.text(0.02, 0.02, 'S1–S8 为 8 颗 ELFO 卫星（圆点为 t=0 位置）；B1–B3 为 DEM 实测坑缘信标（仰角 20.5°–22.3°）\n'
        '深灰区域为真实 DEM 地形遮挡区（地平线 20.1°–22.9°）；仅绘制地平线以上的可见弧段',
        transform=fig.transFigure, fontsize=8.5, color='#5B6770')
fig.tight_layout(rect=[0, 0.04, 1, 1])
fig.savefig(os.path.join(FIG, 'fig2_shackleton_skyplot.png'), facecolor='white')
plt.close(fig)

# ============================================================
# Fig 3: DOP / visible source time series (epoch 1)
# ============================================================
files = {
    '仅 8 星（真实 DEM）': 'timeseries_坑底真实DEM_仅8星.csv',
    '8 星 + 3 信标': 'timeseries_坑底真实DEM_8星+3信标.csv',
    '8 星 + 6 信标': 'timeseries_坑底真实DEM_8星+6信标.csv',
}
cols = ['#14213D', '#1C6E7D', '#F2B84B']
fig, axes = plt.subplots(2, 1, figsize=(10, 7.2), dpi=220, sharex=True)
fig.patch.set_facecolor('white')
for (lab, fn), c in zip(files.items(), cols):
    d = pd.read_csv(os.path.join(RES, fn))
    d = d[d['epoch'] == 1].reset_index(drop=True)
    th = np.arange(len(d)) * 60.0 / 3600.0
    axes[0].plot(th, d['n_src'].to_numpy(), color=c, lw=1.5, label=lab)
    axes[1].plot(th, d['vdop'].to_numpy(), color=c, lw=1.2, alpha=0.9, label=lab)
    axes[1].axhline(d['vdop'].median(), color=c, ls='--', lw=0.9, alpha=0.6)
axes[0].set_ylabel('可见源数（星 + 信标）', fontsize=10)
axes[0].set_title('沙克尔顿坑底 24 h 几何性能（真实 DEM 地形，历元 1）', fontsize=14)
axes[0].set_ylim(3, 15); axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8.5, ncol=3, loc='lower right', frameon=False)
axes[1].set_ylabel('VDOP', fontsize=10); axes[1].set_xlabel('时间 (h)', fontsize=10)
axes[1].set_ylim(0, 25); axes[1].grid(alpha=0.3)
axes[1].set_xlim(0, 24)
axes[1].text(0.5, 22, '虚线为各场景中位值：9.10 / 2.88 / 2.47', fontsize=8.5, color='#5B6770')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig3_dop_timeseries.png'), facecolor='white')
plt.close(fig)
print('figures saved to', FIG)
