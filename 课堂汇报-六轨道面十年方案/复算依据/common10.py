"""Check B1 vs P1 geometric common view in a controlled ten-year replay.
Intervals start at UTC midnight; omit the final end point when counting intervals.
The long-arc design and the B1 horizon use the original site's DEM reference levels.
"""
import argparse,sys,os
from pathlib import Path
import numpy as np
import pandas as pd
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--sim',type=Path,required=True)
p.add_argument('--work',type=Path,required=True)
p.add_argument('--draw',type=int,choices=[1,2,3],required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
sim,work,out=[q.resolve() for q in (a.sim,a.work,a.out)]
out.mkdir(parents=True, exist_ok=True)
os.environ.update(SIM=str(sim),ELFO_REF=str(sim/'optimization/ops_10y/inputs'),ELFO_WORK=str(work),NUMBA_CACHE_DIR=str(work.parent/'numba'))
sys.path.insert(0,str(work))
import check as c
import site_geometry as s
case='hybrid'+str(a.draw)
names=[c.tag(case,i) for i in range(1,9)]
states=[c.data(n) for n in names]
logs=[c.dx(n) for n in names]
cuts=[c.maneuver_indices(v,l[l[:,2]>0]) for v,l in zip(states,logs)]
b=s.beacons3[0]
lam,phi=np.deg2rad([b['lon'],b['lat']])
east=np.array([-np.sin(lam),np.cos(lam),0.])
up=np.array([np.cos(phi)*np.cos(lam),np.cos(phi)*np.sin(lam),np.sin(phi)])
north=np.cross(up,east)
station=up*(s.R_MOON+b['h_km'])
def angles(v):
    e,n,u=v@east,v@north,v@up
    h=np.hypot(e,n)
    az=((np.degrees(np.arctan2(e,n))%360)*2).astype(int)%720
    return az,np.degrees(np.arctan2(u,h)),h
# Rebuild the B1 horizon directly from the project DEM. Ignore terrain within 50 m.
hor=np.zeros(720)
for start in range(0,s.nr,120):
    x,y=np.meshgrid(s.x,s.y[start:start+120])
    la=2*np.arctan(np.hypot(x,y)/(2*s.R_MOON))-np.pi/2
    lo=np.arctan2(x,y)
    r=s.R_MOON+s.H_KM[start:start+120].astype(float)
    xyz=np.stack([r*np.cos(la)*np.cos(lo),r*np.cos(la)*np.sin(lo),r*np.sin(la)],axis=-1)
    ix,el,hh=angles(xyz-station)
    np.maximum.at(hor,ix[hh>.05],el[hh>.05])
print(case,'baseline km',np.linalg.norm(station-s.USER_POS),'B1 horizon range deg',hor.min(),hor.max(),flush=True)
T=3653*1440
common=np.zeros((T+1,8),bool)
ps=np.empty(T+1,np.uint8)
min_margin=100.
for start in range(0,T+1,35*1440):
    sl=slice(start,min(start+35*1440,T+1))
    ts=np.arange(sl.start,sl.stop)*60.
    xyz=np.stack([c.piece(v,ci,ts) for v,ci in zip(states,cuts)])
    P=c.los(xyz)[:,:,3].astype(bool)
    i,el,_=angles(xyz-station)
    gap=el-hor[i]
    min_margin=min(min_margin,gap[P].min())
    common[sl]=(P & (gap>0)).T
    ps[sl]=P.sum(0)
loss=int((ps-common.sum(1)).sum())
print(case,'all epochs',len(ps),'P1 links',int(ps.sum()),'lacking B1',loss,'min margin deg',min_margin)
assert min(ps)==4 and len(ps)==5260321
assert 0<=loss and min_margin>0 and loss==0, "If the reference lacks a measurement, the uniform correction budget must be revisited."
def rows(scope,x):
    for m in [1,5,10]:
        co=x.reshape(-1,m,8).all(1).sum(1)
        yield [case,scope,m,len(co),co.min(),co.mean(),(co>=4).sum(),(co>=5).sum(),(co>=5).mean()*100,int(ps.sum()),loss,min_margin]
r=list(rows('10y',common[:T]))
for day in [1,10,19]:
    r.extend(rows('Dec'+str(day),common[(day-1)*1440:day*1440]))
frame=pd.DataFrame(r,columns='case scope minutes windows min_common mean_common common_ge4 common_ge5 pct_ge5 links_all_epochs missing_all_epochs min_clearance_deg_all_epochs'.split())
if a.draw==1 and (out/'common.csv').exists():
    ref=pd.read_csv(out/'common.csv')
    match=['windows','min_common','mean_common','common_ge4','common_ge5']
    assert np.allclose(frame.loc[3:,match].values,ref[match].values)
print(frame.iloc[:3].to_string(index=False))
frame.to_csv(out/(case+'_common.csv'),index=False,float_format='%.12g')
print('PASS',case,flush=True)
