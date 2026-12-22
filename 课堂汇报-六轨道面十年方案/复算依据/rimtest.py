"""Supplementary check of direct line of sight to the three proposed beacons.
A regular 9 x 9 DEM grid around P1, not a coverage probability.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd,sys
from scipy.ndimage import map_coordinates
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--sim',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
sys.path.insert(0,str(a.sim/'scripts'))
import site_geometry as g
def ground(row,col,mast):
 x=g.x[col];y=g.y[row]
 lat=-np.pi/2+2*np.arctan(np.hypot(x,y)/(2*g.R_MOON))
 lon=np.arctan2(x,y)
 return (g.R_MOON+float(g.H_KM[row,col])+mast*.001)*np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
def beacon(b,h):
 lat,lon=np.deg2rad([b['lat'],b['lon']])
 return (g.R_MOON+b['h_km']+h*.001)*np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
def clr(s,t,ds=5):
 n=int(np.ceil(1e3*np.linalg.norm(s-t)/ds))
 pt=s+np.arange(1,n)[:,None]/n*(t-s)
 r=np.linalg.norm(pt,axis=1)
 la=np.arcsin(pt[:,2]/r)
 ln=np.arctan2(pt[:,1],pt[:,0])
 pr=2*g.R_MOON*np.tan((np.pi/2+la)/2)
 row=g.OFF-pr*np.cos(ln)/g.PIX_KM-g.ROW0
 col=g.OFF+pr*np.sin(ln)/g.PIX_KM-g.COL0
 assert min(row.min(),col.min())>=0 and row.max()<g.nr-1 and col.max()<g.nc-1
 z=map_coordinates(g.H_KM,[row,col],order=1)
 d=(r-g.R_MOON-z)*1000
 return d.min()
rows=[]
for m in (5,10):
 for dy in range(-1000,1001,250):
    for dx in range(-1000,1001,250):
        # Fractional nominal horizontal increments on the DEM grid. Bilinear interpolation in height.
        x=g.x[g.uc]+dx/1000;y=g.y[g.ur]+dy/1000
        lat=-np.pi/2+2*np.arctan(np.hypot(x,y)/(2*g.R_MOON));lon=np.arctan2(x,y)
        z=map_coordinates(g.H_KM,[[g.ur-dy/20.],[g.uc+dx/20.]],order=1)[0]
        s=(g.R_MOON+float(z)+.002)*np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
        obs=[clr(s,beacon(b,m)) for b in g.beacons3]
        fine=[clr(s,beacon(b,m),1) for b in g.beacons3]
        if min(fine)<1.0:
            sub=[clr(s,beacon(b,m),.1) for b in g.beacons3]
            assert sum(u>0 for u in fine)==sum(u>0 for u in sub)
            print('sub-metre numerical check',m,dx,dy,sub)
        rows.append([m,dx,dy,*fine,sum(u>0 for u in fine),sum(u>0 for u in obs)])
df=pd.DataFrame(rows,columns='mast_m x_offset_m y_offset_m B1_clearance_m B2_clearance_m B3_clearance_m n_visible n_at_5m_step'.split())
print(df.groupby(['mast_m','n_visible']).size())
print(df[(df.x_offset_m==0)&(df.y_offset_m==0)].to_string(index=False))
print(df.iloc[:,3:6].min(), '5m vs 1m step differences',sum(df.n_visible!=df.n_at_5m_step))
df.to_csv(a.out/'rim_grid.csv',index=False)
