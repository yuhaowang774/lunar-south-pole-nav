# -*- coding: utf-8 -*-
"""
月面局部导航几何仿真后处理（真实 LOLA DEM 版）
- 读取 LOLA LDEM_875S_20M 沙克尔顿区域 DEM 窗口，计算坑底用户 360° 真实地形地平线
- 读取 3 个历元的 GMAT 月心月固 8 星 ELFO 星历
- 在真实信标站址（坑缘高地 DEM 可见点）下计算 HDOP/VDOP/PDOP/GDOP 与可用性
"""
import os, glob
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(ROOT, 'results')
os.makedirs(OUT, exist_ok=True)

from site_geometry import (DEM, USER_LAT, USER_LON, USER_H, horizon, az_centers, horizon_at,
                           beacons3, beacons6, beacon_rows, sat_enu)
pd.DataFrame({'az_deg': az_centers, 'horizon_deg': horizon}).to_csv(
    os.path.join(OUT, 'horizon_profile.csv'), index=False, encoding='utf-8-sig')

print('user: lat %.4f lon %.4f h %.3f km; horizon min/med/max = %.1f / %.1f / %.1f deg' % (
    USER_LAT, USER_LON, USER_H, horizon.min(), np.median(horizon), horizon.max()))

for tag, sites in [('3信标', beacons3), ('6信标', beacons6)]:
    print(tag)
    for s in sites:
        print('  az %.1f el %.1f dist %.2f km lat %.3f lon %.1f h %.0f m visible=%s' % (
            s['az'], s['el'], s['dist_km'], s['lat'], s['lon'], s['h_km'] * 1000, s['visible']))

# ---- 读取多历元 GMAT 星历 ----
files = sorted(glob.glob(os.path.join(DATA, 'elfo8_moonfixed_60s_ep*.txt')))
if not files:
    files = [os.path.join(DATA, 'elfo8_moonfixed_60s.txt')]
print('episode files:', [os.path.basename(f) for f in files])
EPOS = []
for f in files:
    df = pd.read_csv(f, sep=r'\s+')
    nT = len(df)
    nS = (df.shape[1] - 1) // 3
    EPOS.append(df.iloc[:, 1:].to_numpy().reshape(nT, nS, 3))

def run_scenario(name, mode, n_beacon=0, sites=None):
    gd, vd, hd, pdv, cond, n_src, n_sat = [], [], [], [], [], [], []
    per_epoch = []
    for ei, pos in enumerate(EPOS):
        azS, elS = sat_enu(pos)
        bea = beacon_rows(sites) if sites else []
        g_ep = []
        for k in range(pos.shape[0]):
            G = []
            cnt = 0
            for j in range(pos.shape[1]):
                if mode == 'open':
                    vis = elS[k, j] > 5.0
                else:
                    vis = elS[k, j] > horizon_at(azS[k, j])
                if vis:
                    az, el = azS[k, j], elS[k, j]
                    ar, er = np.radians(az), np.radians(el)
                    ue = np.cos(er) * np.sin(ar)   # 局部 ENU 下方向余弦
                    un = np.cos(er) * np.cos(ar)
                    uu = np.sin(er)
                    G.append([-ue, -un, -uu, 1.0])
                    cnt += 1
            n_sat.append(cnt)
            for b in bea:
                G.append(b)
            n_src.append(len(G))
            if len(G) >= 4 and np.linalg.matrix_rank(G) == 4:
                H = np.array(G)
                Q = np.linalg.inv(H.T @ H)
                d = np.sqrt(np.diag(Q))
                hdv = np.sqrt(d[0] ** 2 + d[1] ** 2)
                vdv = d[2]
                pdopv = np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
                gdopv = np.sqrt(np.trace(Q))
                hd.append(hdv); vd.append(vdv); pdv.append(pdopv); gd.append(gdopv)
                cond.append(np.linalg.cond(H))
                g_ep.append(gdopv)
            else:
                hd.append(np.nan); vd.append(np.nan); pdv.append(np.nan); gd.append(np.nan); cond.append(np.nan)
        per_epoch.append(float(np.nanmedian(g_ep)) if g_ep else np.nan)
    res = {
        'scenario': name, 'mode': mode, 'beacons': n_beacon,
        'availability_pct': float(np.mean(np.isfinite(gd)) * 100),
        'mean_sat_visible': float(np.mean(n_sat)), 'min_sat_visible': int(np.min(n_sat)),
        'mean_source_visible': float(np.mean(n_src)),
        'median_HDOP': float(np.nanmedian(hd)), 'median_VDOP': float(np.nanmedian(vd)),
        'median_PDOP': float(np.nanmedian(pdv)), 'median_GDOP': float(np.nanmedian(gd)),
        'p95_GDOP': float(np.nanpercentile(gd, 95)), 'median_cond_H': float(np.nanmedian(cond)),
        'unavailable_pct': float(np.mean(~np.isfinite(gd)) * 100),
        'per_epoch_median_GDOP': per_epoch,
    }
    ts = pd.DataFrame({'epoch': np.repeat(np.arange(1, len(EPOS) + 1), EPOS[0].shape[0]),
                       'gdop': gd, 'vdop': vd, 'hdop': hd, 'pdop': pdv,
                       'n_src': n_src, 'n_sat': n_sat})
    return res, ts

scenarios = [
    ('开阔（5°掩膜）· 仅8星', 'open', 0, None),
    ('坑底真实DEM · 仅8星', 'dem', 0, None),
    ('坑底真实DEM · 8星+3信标', 'dem', 3, beacons3),
    ('坑底真实DEM · 8星+6信标', 'dem', 6, beacons6),
]
results = []
for name, mode, nb, sites in scenarios:
    r, ts = run_scenario(name, mode, nb, sites)
    results.append(r)
    ts.to_csv(os.path.join(OUT, f"timeseries_{name.replace(' ', '').replace('·', '_').replace('（','').replace('）','')}.csv"),
              index=False, encoding='utf-8-sig')

res_df = pd.DataFrame(results)
res_df.drop(columns=['per_epoch_median_GDOP']).to_csv(os.path.join(OUT, 'summary.csv'), index=False, encoding='utf-8-sig')

with open(os.path.join(OUT, 'summary.txt'), 'w', encoding='utf-8') as f:
    f.write('月面局部导航几何仿真（真实 LOLA DEM + 3 次独立 24 h GMAT 8 星，Luna BodyInertial 初始化）\n')
    f.write('DEM: LOLA LDEM_875S_20M (20 m/px, 1737.4 km 球参考), 窗口 %dx%d\n' % DEM.shape)
    f.write('用户: lat %.4f lon %.4f h %.3f km; 地形地平线 min/median/max = %.2f / %.2f / %.2f deg\n' % (
        USER_LAT, USER_LON, USER_H, horizon.min(), np.median(horizon), horizon.max()))
    f.write('历元文件: %s\n' % ', '.join(os.path.basename(x) for x in files))
    f.write('信标站址（DEM 实测坑缘点）:\n')
    for n, sites in [('3信标', beacons3), ('6信标', beacons6)]:
        for s in sites:
            f.write('  [%s] az %.1f el %.1f dist %.2f km lat %.3f lon %.1f h %.0f m visible=%s\n' % (
                n, s['az'], s['el'], s['dist_km'], s['lat'], s['lon'], s['h_km'] * 1000, s['visible']))
    f.write('\n')
    f.write(res_df.drop(columns=['per_epoch_median_GDOP']).to_string(index=False))
    f.write('\n\n各历元中位 GDOP:\n')
    for r in results:
        f.write('  %s: %s\n' % (r['scenario'], ['%.2f' % x for x in r['per_epoch_median_GDOP']]))
    keys = {r['scenario']: r for r in results}
    a = keys['坑底真实DEM · 仅8星']; b = keys['坑底真实DEM · 8星+3信标']; c = keys['坑底真实DEM · 8星+6信标']
    f.write('\n坑底仅8星 -> +3信标: HDOP %.2f→%.2f (%.1f%%), VDOP %.2f→%.2f (%.1f%%), GDOP %.2f→%.2f (%.1f%%, P95 %.2f→%.2f)\n' % (
        a['median_HDOP'], b['median_HDOP'], (b['median_HDOP'] / a['median_HDOP'] - 1) * 100,
        a['median_VDOP'], b['median_VDOP'], (b['median_VDOP'] / a['median_VDOP'] - 1) * 100,
        a['median_GDOP'], b['median_GDOP'], (b['median_GDOP'] / a['median_GDOP'] - 1) * 100,
        a['p95_GDOP'], b['p95_GDOP']))
    f.write('坑底仅8星 -> +6信标: HDOP %.2f→%.2f (%.1f%%), VDOP %.2f→%.2f (%.1f%%), GDOP %.2f→%.2f (%.1f%%, P95 %.2f→%.2f)\n' % (
        a['median_HDOP'], c['median_HDOP'], (c['median_HDOP'] / a['median_HDOP'] - 1) * 100,
        a['median_VDOP'], c['median_VDOP'], (c['median_VDOP'] / a['median_VDOP'] - 1) * 100,
        a['median_GDOP'], c['median_GDOP'], (c['median_GDOP'] / a['median_GDOP'] - 1) * 100,
        a['p95_GDOP'], c['p95_GDOP']))

print(open(os.path.join(OUT, 'summary.txt'), encoding='utf-8').read())

