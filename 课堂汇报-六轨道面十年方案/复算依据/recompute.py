"""Reproduce the supplementary statistics in the class presentation after running ops_10y/src/replay.py.
Example: python recompute.py --sim ../../月面局部导航仿真 --work D:/gmat_work/replay_ops_1 --draw 1 --out results
"""
import argparse,os,sys
from pathlib import Path
import numpy as np, pandas as pd
from numba import njit
from scipy.interpolate import make_interp_spline
pa=argparse.ArgumentParser(description=__doc__)
pa.add_argument('--sim',required=True,type=Path)
pa.add_argument('--work',required=True,type=Path)
pa.add_argument('--out',required=True,type=Path)
pa.add_argument('--draw',required=True,type=int,choices=(1,2,3))
pa.add_argument('--media',action='store_true')
opt=pa.parse_args()
sim,work,out=[s.resolve() for s in (opt.sim,opt.work,opt.out)]
out.mkdir(exist_ok=True,parents=True)
ops=sim/'optimization/ops_10y'
os.environ.update(SIM=str(sim),ELFO_REF=str(ops/'inputs'),ELFO_WORK=str(work),NUMBA_CACHE_DIR=str(work.parent/'numba'))
sys.path.insert(0,str(work))
import check as c
from site_geometry import east,north,up,USER_POS,beacons3,beacons6,beacon_rows,USER_LAT,USER_LON,USER_H,horizon,sat_enu
case='hybrid'+str(opt.draw)
A=[c.tag(case,j) for j in range(1,9)]
aa=[c.data(tag) for tag in A]
bb=[c.dx(tag) for tag in A]
pp=[c.maneuver_indices(a,b[b[:,2]>0]) for a,b in zip(aa,bb)]
B=np.array(beacon_rows(beacons3));B6=np.array(beacon_rows(beacons6))
assert np.array_equal(B.T@B,c.C3)
C=[c.C0,c.C3,B6.T@B6]+[b.T@b for b in [np.delete(B,i,axis=0) for i in range(3)]]
names=['sat','rim3','rim6','without_B1','without_B2','without_B3']
def inpos(a,p,t):
    cuts=np.r_[0,p,len(a)-1]
    result=np.full((len(t),3),np.nan)
    for i,j in zip(cuts,cuts[1:]):
        take=(t>=a[i,0]-1e-5)&(t<=a[j,0]+1e-5)
        if take.any():result[take]=c.spline(a[i:j+1],t[take],slice(1,4))
    assert np.isfinite(result).all()
    return result
if opt.media:
    t=np.arange(1441,dtype=float)*60.
    fixed=np.stack([c.piece(a,p,t) for a,p in zip(aa,pp)],axis=1)
    inertial=np.stack([inpos(a,p,t) for a,p in zip(aa,pp)],axis=1)
    assert np.max(abs(c.norm(fixed)-c.norm(inertial)))<.01
    az,el=sat_enu(fixed)
    sky=c.los(fixed)[:,:,3].astype(bool)
    np.savez(out/'day1.npz',fixed=fixed,inertial=inertial,az=az,el=el,sky=sky,t=t)
    for k in [0,9,18]:
        sub=np.stack([c.piece(a,p,t+k*86400.) for a,p in zip(aa,pp)],axis=1)
        np.savez(out/f'epoch{k+1:02d}.npz',pos=sub,t=t+k*86400.)
    print('USER',USER_LAT,USER_LON,USER_H,'horizon',np.percentile(horizon,[0,50,100]),'\n',beacons3)
    print('day 1 at 0',np.c_[az[0],el[0],sky[0]],flush=True)
    pd.DataFrame(beacons3).to_csv(out/'beacons.csv',index=False)
    pd.DataFrame(dict(source=[f'S{i}' for i in range(1,9)]+['B1','B2','B3'],az=np.r_[az[0],[x['az'] for x in beacons3]],el=np.r_[el[0],[x['el'] for x in beacons3]],visible=np.r_[sky[0],np.ones(3,bool)])).to_csv(out/'start.csv',index=False)

@njit(cache=True)
def pos_bias(H,Q):
    # Norm of the ENU part of (H'WH)^(-1) h' * 30 / sigma_sat^2. Clock eliminated.
    z=np.zeros(H.shape[1])
    for t in range(len(z)):
        mat=Q.copy()
        high=-2.
        k=-1
        for j in range(8):
            h=H[j,t]
            if h[3]>0:
                if h[2]>high:high=h[2];k=j
                for u in range(4):
                    for v in range(u,4):mat[u,v]+=h[u]*h[v]
        n=mat[3,3];x=mat[0,3]/n;y=mat[1,3]/n;u=mat[2,3]/n
        a=mat[0,0]-n*x*x;b=mat[0,1]-n*x*y;d=mat[0,2]-n*x*u
        e=mat[1,1]-n*y*y;f=mat[1,2]-n*y*u;g=mat[2,2]-n*u*u
        s=e*g-f*f;l=d*f-b*g;m=b*f-d*e;o=a*g-d*d;r=b*d-a*f;q=a*e-b*b
        det=a*s+b*l+d*m
        if det<1.e-11 or min(q,s,o)<=0:
            z[t]=np.nan
            continue
        rx=H[k,t,0]-x;ry=H[k,t,1]-y;rz=H[k,t,2]-u
        z[t]=30*np.sqrt((s*rx+l*ry+m*rz)**2+(l*rx+o*ry+r*rz)**2+(m*rx+r*ry+q*rz)**2)/det
    return z
N=3653*1440+1
sats=np.empty(N,np.uint8)
ids=np.arange(8)
values={}
def put(key,sl,x):
    if key not in values:values[key]=np.empty(N)
    values[key][sl]=x
for start in range(0,N,35*1440):
    sl=slice(start,min(start+35*1440,N))
    ts=np.arange(sl.start,sl.stop)*60.
    P=np.stack([c.piece(a,p,ts) for a,p in zip(aa,pp)])
    H=c.los(P)
    sats[sl]=(H[:,:,3]>0).sum(0)
    for i,(name,q) in enumerate(zip(names,C)):
        n,v,p,g=c.dops(H,ids,q)
        valid=g<1e6
        good=np.flatnonzero(valid)
        test=good[::1001]
        h=H[:,test,:].transpose(1,0,2)
        cov=np.linalg.inv(h.transpose(0,2,1)@h+q)
        assert np.allclose(np.sqrt(cov[:,2,2]),v[test],rtol=2e-6)
        assert np.allclose(np.sqrt(np.trace(cov,axis1=1,axis2=2)),g[test],rtol=2e-6)
        if i!=0:assert valid.all()
        for key,x in zip(['V','P','G'],(v,p,g)):
            if i>2 and key!='V':continue
            put(name+'_'+key,sl,np.where(valid,x,np.nan))
        if i==0:put('sat_H',sl,np.where(valid,np.sqrt(np.maximum(p*p-v*v,0)),np.nan))
        if i in [1,2]:put(name+'_H',sl,np.sqrt(p*p-v*v))
        for sig in ([5.,2.5] if i==1 else [5.]):
            qq=q*(sig/1.3)**2
            _,wv,wp,wg=c.dops(H,ids,qq)
            assert np.array_equal(valid,wg<1e6)
            key=name+f'_sigma{sig:g}'
            put(key+'_3D',sl,np.where(valid,wp*sig,np.nan))
            if i<3:
                put(key+'_U',sl,np.where(valid,wv*sig,np.nan))
                put(key+'_H',sl,np.where(valid,np.sqrt(np.maximum(wp**2-wv**2,0))*sig,np.nan))
            wt=np.linalg.inv(h.transpose(0,2,1)@h+qq)
            assert np.allclose(np.sqrt(np.trace(wt[:,:3,:3],axis1=1,axis2=2)),wp[test],rtol=2e-6)
            if i<=1 and sig==5:
                bias=pos_bias(H,qq)
                selected=np.argmax(np.where(h[:,:,3]>0,h[:,:,2],-2.),axis=1)
                delta=(wt@h[np.arange(len(test)),selected,:,None])[:,:3,0]*30.
                assert np.allclose(c.norm(delta),bias[test],rtol=2e-6)
                assert np.array_equal(np.isfinite(bias),valid)
                put(name+'_bias',sl,bias)
    if start%(35*1440*20)==0: print(case,start//1440,flush=True)
rows=[]
values['sat_sigma11_3D']=values['sat_P']*11.
values['sat_count']=sats
for key,val in values.items():
    ok=val[np.isfinite(val)]
    rows.append([case,key,len(ok),*np.percentile(ok,[0,5,50,95,100])])
df=pd.DataFrame(rows,columns='case metric n min p05 p50 p95 max'.split())
df.to_csv(out/f'{case}_metrics.csv',index=False,float_format='%.12g')
print(df[['metric','n','p50','p95']].round(6).to_string(index=False))
rez=pd.read_csv(ops/'data/comparison.csv').set_index('case').loc[case]
assert int(np.min(sats))==rez.sat_min and abs(100*np.mean(sats>=5)-rez.ge5)<1e-7
assert abs(100*np.mean(np.isfinite(values['sat_G']))-rez.sat_avail)<1e-7
assert abs(100*np.mean(values['sat_P']<=10.)-rez.pdop10)<1e-7
assert abs(np.median(values['rim3_V'])-rez.v50)<1e-8
assert abs(np.median(values['rim3_G'])-rez.g50)<1e-8
print(case,'VDOP gain %',100*(1-np.median(values['rim3_V'])/np.nanmedian(values['sat_V'])))
print('counts',np.unique(sats,return_counts=True))
print('day1 peak',np.nanmax(values['sat_V'][:1441]),np.nanargmax(values['sat_V'][:1441]),'start',values['sat_V'][0],values['rim3_V'][0])
pd.DataFrame(dict(minute=np.arange(1441),**{k:v[:1441] for k,v in values.items()})).to_csv(out/f'{case}_day1.csv',index=False)
print('PASS',case,flush=True)
