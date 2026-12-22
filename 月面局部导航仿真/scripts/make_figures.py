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

COLORS = ['#087f83', '#14868c', '#235b7d', '#2c7090', '#008a78', '#c98322', '#bd6b0b', '#c25221']
PLANE_COLORS = ['#2EC4B6', '#F2B84B']

# ============================================================
# Fig 1: Constellation geometry (3D inertial + 2D orbital plane)
# ============================================================
from matplotlib.lines import Line2D
MU = 4902.800066
from gen_elfo_gmat import A, INC, AOP, configuration
config=configuration()
ECC=config['ecc']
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


layout=sorted(config['layout'])
planes=sorted({r for r,m in layout})
nu=np.linspace(0,2*np.pi,720)
radius=P_SEMI/(1+ECC*np.cos(nu))
fig=plt.figure(figsize=(13,7.2),dpi=175)
ax=fig.add_axes([.01,.05,.58,.89],projection='3d')
u,v=np.mgrid[0:2*np.pi:70j,0:np.pi:36j]
ax.plot_surface(R_Moon*np.cos(u)*np.sin(v),R_Moon*np.sin(u)*np.sin(v),R_Moon*np.cos(v),
                color='#bcc5cd',linewidth=0,alpha=.96)
palette=['#007d85','#d7812f','#5671ba','#b44252','#7d4bb7','#2f833e','#453f64','#836139']
for j,r in enumerate(planes):
    xyz=nu_to_xyz(nu,radius,r)
    ax.plot(*xyz.T,color=palette[j],lw=1.9)
for sid,(r,m) in enumerate(layout,1):
    xyz=orbit_xyz_M(m,r)
    ax.scatter(*xyz,s=47,color=palette[planes.index(r)],edgecolors='white')
    ax.text(*xyz,' S'+str(sid),fontsize=8)
ax.view_init(elev=21,azim=35)
ax.set_box_aspect((1,1,1))
for fn in [ax.set_xlim,ax.set_ylim]:fn(-13000,13000)
ax.set_zlim(-19000,7000)
ax.set(xlabel='X (km)',ylabel='Y (km)',zlabel='Z (km)')
ax.tick_params(labelsize=7)
fig.text(.05,.94,f'月球南极导航星座   /   {len(planes)} 个轨道面，8 颗卫星',fontsize=18,weight='bold',color='#142c43')
fig.text(.60,.865,'初始轨道根数',fontsize=14,color='#142c43',weight='bold')
fig.text(.60,.805,f'a = {A:.0f} km     e = {ECC:g}     i = {INC}°     ω = {AOP:g}°',fontsize=11)
for j,(x,t) in enumerate(zip([.60,.69,.83],['卫星','RAAN  Ω','平近点角  M'])):
    fig.text(x,.725,t,color='#556579',fontsize=11)
for i,(r,m) in enumerate(layout):
    y=.66-.065*i
    for x,t in zip([.60,.69,.83],[f'S{i+1}',f'{r}°',f'{m}°']):
        fig.text(x,y,t,fontsize=12,color=palette[planes.index(r)],weight='bold')
fig.text(.60,.115,'月心惯性系  /  Luna BodyInertial',fontsize=10,color='#52647a')
fig.text(.60,.07,'2026-12-01  00:00 UTC   ·   初始瞬时椭圆',fontsize=10,color='#52647a')
fig.savefig(os.path.join(FIG,'fig1_elfo_constellation_3d.png'),facecolor='white')
plt.close(fig)

# Fig 2: Skyplot at Shackleton crater floor with real DEM horizon
# ============================================================
from site_geometry import sat_enu, beacons3
azs, els = sat_enu(pos)
hor = pd.read_csv(os.path.join(RES, 'horizon_profile.csv'))
h_az = hor['az_deg'].to_numpy()
h_el = hor['horizon_deg'].to_numpy()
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
    vis = el > h_el[(az / .5).astype(int) % len(h_el)]
    azv, rv = az[vis], 90.0 - el[vis]
    # split visible segments so wrap-around doesn't draw straight lines
    if len(azv) > 0:
        seg = np.where((np.abs(np.diff(azv)) > 180) | (np.diff(np.flatnonzero(vis))>1))[0] + 1
        for a_seg, r_seg in zip(np.split(azv, seg), np.split(rv, seg)):
            if len(a_seg) > 1:
                ax.plot(np.radians(a_seg), r_seg, color=COLORS[i], lw=2.0, alpha=0.95, zorder=3)
    # starting point at t=0 if visible
    if vis[0]:
        ax.scatter(np.radians(az[0]), 90.0 - el[0], s=42, color=COLORS[i],
                   edgecolors='white', linewidths=0.8, zorder=7)
        dx,dy = [(4,-18),(4,-23),(18,19),(-16,21),(-4,20),(0,0),(-4,21),(12,20)][i]
        ax.annotate(f'S{i+1}', (np.radians(az[0]), 90.0 - el[0]), xytext=(dx,dy),
                    textcoords='offset points', fontsize=12.5, ha='center',va='center',color=COLORS[i],fontweight='bold',zorder=11,
                    arrowprops=dict(arrowstyle='-',color=COLORS[i],lw=0.9,shrinkB=3),
                    bbox=dict(boxstyle='round,pad=.1',facecolor='white',edgecolor='none',alpha=.9))
beacons = [(b['az'],b['el']) for b in beacons3]
for k, (ba, be) in enumerate(beacons):
    ax.scatter(np.radians(ba), 90.0 - be, s=110, marker='^', color='#D62828',
               edgecolors='white', linewidths=0.9, zorder=9)
    ax.annotate(f'B{k+1}', (np.radians(ba), 90.0 - be), xytext=[(9,-17),(-21,4),(6,4)][k],
                textcoords='offset points', fontsize=12, color='#b9252c', fontweight='bold', zorder=10)

ax.set_ylim(0, 90)
ax.set_yticks([0, 30, 60, 90])
ax.set_yticklabels(['90°', '60°', '30°', '0°'], fontsize=8, color='#5B6770')
ax.set_rlabel_position(250)
ax.set_thetagrids(np.arange(0, 360, 45), labels=['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'], fontsize=11)
ax.grid(color='#CBD5DF', lw=0.8)
ax.spines['polar'].set_color('#B8C4CE')
ax.set_title('沙克尔顿坑底首日天空图', fontsize=18, weight='bold',pad=17,color='#112e43')
fig.text(.50,.058,'蓝绿色为 A 面，橙色为 B 面，灰色表示地形遮挡。', ha='center', fontsize=12.5, color='#344960')
fig.text(.50,.022,'圆点标出起始可见卫星，S6 当时不可见。红色三角为坑缘信标。',ha='center',fontsize=12.5,color='#344960')
fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(os.path.join(FIG, 'fig2_shackleton_skyplot.png'), facecolor='white')
import shutil
shutil.copyfile(os.path.join(FIG, 'fig2_shackleton_skyplot.png'),os.path.join(FIG,'fig8_skyplot.png'))
plt.close(fig)

# ============================================================
# Fig 3: DOP / visible source time series (epoch 1)
# ============================================================
files = {
    '仅 8 星（真实 DEM）': 'timeseries_坑底真实DEM_仅8星.csv',
    '8 星 + 3 信标': 'timeseries_坑底真实DEM_8星+3信标.csv',
    '8 星 + 6 信标': 'timeseries_坑底真实DEM_8星+6信标.csv',
}
cols = ['#112e43', '#087d79', '#b36a0e']
fig, axes = plt.subplots(2, 1, figsize=(10, 7.2), dpi=220, sharex=True)
fig.patch.set_facecolor('white')
medians=[]
for (lab, fn), c in zip(files.items(), cols):
    d = pd.read_csv(os.path.join(RES, fn))
    d = d[d['epoch'] == 1].reset_index(drop=True)
    th = np.arange(len(d)) * 60.0 / 3600.0
    axes[0].plot(th, d['n_src'].to_numpy(), color=c, lw=1.5, label=lab)
    axes[1].plot(th, d['vdop'].to_numpy(), color=c, lw=1.2, alpha=0.9, label=lab)
    medians.append(d['vdop'].median())
    axes[1].axhline(d['vdop'].median(), color=c, ls='--', lw=0.9, alpha=0.6)
axes[0].set_ylabel('可见源数（星 + 信标）', fontsize=10)
axes[0].set_title('沙克尔顿坑底 24 h 几何性能（真实 DEM 地形，历元 1）', fontsize=14)
axes[0].set_ylim(3, 15); axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8.5, ncol=3, loc='lower right', frameon=False)
axes[1].set_ylabel('VDOP', fontsize=10); axes[1].set_xlabel('时间 (h)', fontsize=10)
axes[1].set_ylim(0, 25); axes[1].grid(alpha=0.3)
axes[1].set_xlim(0, 24)
axes[1].text(0.5, 22, '虚线为各场景中位值  '+' / '.join(f'{v:.2f}' for v in medians), fontsize=8.5, color='#5B6770')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig3_dop_timeseries.png'), facecolor='white')
plt.close(fig)
print('figures saved to', FIG)
