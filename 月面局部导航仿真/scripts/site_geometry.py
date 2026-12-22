"""Site geometry shared by the constellation search and DEM postprocessing."""
import os
import numpy as np
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')

R_MOON = 1737.4
PIX_KM = 0.02
DEM = np.load(os.path.join(DATA, 'dem', 'shackleton_20m.npy'))
META = np.load(os.path.join(DATA, 'dem', 'shackleton_20m_meta.npz'))
H_KM = DEM.astype(np.float32) * 0.5 / 1000.0          # DN*0.5 m -> km
ROW0, COL0, OFF = float(META['row0']), float(META['col0']), float(META['offset'])

# ---- DEM 网格 -> 月心月固三维坐标 ----
nr, nc = H_KM.shape
rows = np.arange(nr) + ROW0
cols = np.arange(nc) + COL0
x = (cols - OFF) * PIX_KM
y = (OFF - rows) * PIX_KM
X, Y = np.meshgrid(x, y)
rxy = np.hypot(X, Y)
colat = 2 * np.arctan(rxy / (2 * R_MOON))
LAT = np.degrees(-(np.pi / 2 - colat))
LON = np.degrees(np.arctan2(X, Y)) % 360.0
RAD = R_MOON + H_KM
POS = np.stack([RAD * np.cos(np.radians(LAT)) * np.cos(np.radians(LON)),
                RAD * np.cos(np.radians(LAT)) * np.sin(np.radians(LON)),
                RAD * np.sin(np.radians(LAT))], axis=-1)

# ---- 用户在沙克尔顿坑底（公布坐标 -89.66, 129.2 对应的 DEM 像素）----
plat, plon = -89.66, 129.20
pr = 2 * R_MOON * np.tan(np.radians((90 + plat) / 2))
colp = OFF + pr * np.sin(np.radians(plon)) / PIX_KM
rowp = OFF - pr * np.cos(np.radians(plon)) / PIX_KM
ur, uc = int(round(rowp - ROW0)), int(round(colp - COL0))
USER_POS = POS[ur, uc]
USER_LAT, USER_LON, USER_H = LAT[ur, uc], LON[ur, uc], H_KM[ur, uc]

ulat, ulon = np.radians(USER_LAT), np.radians(USER_LON)
up = np.array([np.cos(ulat) * np.cos(ulon), np.cos(ulat) * np.sin(ulon), np.sin(ulat)])
east = np.array([-np.sin(ulon), np.cos(ulon), 0.0])
north = np.array([-np.sin(ulat) * np.cos(ulon), -np.sin(ulat) * np.sin(ulon), np.cos(ulat)])

# ---- 360° 地形地平线（0.5° 分箱）----
D = POS - USER_POS
de, dn, du = D @ east, D @ north, D @ up
dh = np.hypot(de, dn)
AZ = np.degrees(np.arctan2(de, dn)) % 360.0
EL = np.degrees(np.arctan2(du, dh))
NB = 720
step = 360.0 / NB
mask = dh > 0.05
bins = (AZ[mask] / step).astype(int) % NB
horizon = np.full(NB, -90.0)
np.maximum.at(horizon, bins, EL[mask])
az_centers = (np.arange(NB) + 0.5) * step
def horizon_at(az_deg):
    idx = np.floor((az_deg % 360.0) / step).astype(int) % NB
    return horizon[idx]

# ---- 真实信标站址：按方位扇区在 DEM 上选仰角最高的坑缘可见点 ----
def pick_beacons(n):
    sites = []
    for k in range(n):
        az0 = k * 360.0 / n
        da = (AZ - az0 + 180.0) % 360.0 - 180.0
        cand = (np.abs(da) < 10.0) & (dh > 5.0) & (dh < 20.0)
        el2 = np.where(cand, EL, -999.0)
        idx = np.unravel_index(np.argmax(el2), el2.shape)
        site = {
            'az_target': az0, 'az': float(AZ[idx]), 'el': float(EL[idx]),
            'dist_km': float(dh[idx]), 'lat': float(LAT[idx]), 'lon': float(LON[idx]),
            'h_km': float(H_KM[idx]),
            'visible': bool(EL[idx] >= horizon_at(np.array([AZ[idx]]))[0] - 0.15),
        }
        sites.append(site)
    return sites

beacons3 = pick_beacons(3)
beacons6 = pick_beacons(6)
def sat_enu(pos):
    """pos: (nT,nS,3) -> az,el (deg) in user ENU"""
    rho = pos - USER_POS
    dist = np.linalg.norm(rho, axis=-1)
    u = rho / dist[..., None]
    e = u @ east; n = u @ north; z = u @ up
    az = np.degrees(np.arctan2(e, n)) % 360.0
    el = np.degrees(np.arcsin(np.clip(z, -1, 1)))
    return az, el

def beacon_rows(sites):
    rows = []
    for s in sites:
        ar, er = np.radians(s['az']), np.radians(s['el'])
        ue = np.cos(er) * np.sin(ar)
        un = np.cos(er) * np.cos(ar)
        uu = np.sin(er)
        rows.append(np.array([-ue, -un, -uu, 1.0]))
    return rows


# Keep only the small quantities needed after the DEM scan.
del D, de, dn, du, dh, X, Y, POS, LAT, LON, RAD, AZ, EL, rxy, colat, mask, bins
