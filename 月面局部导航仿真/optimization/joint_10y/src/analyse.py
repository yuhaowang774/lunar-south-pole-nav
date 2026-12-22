from util import *
from base import base
from scipy.interpolate import make_interp_spline
from scipy.optimize import minimize_scalar, brentq
from datetime import datetime,timedelta
import json,itertools,pandas as pd
sys.path.insert(0,str(SIM/'scripts'))
from optimize_elfo import los,dops,C0,C3,B
from numba import njit
def save(df,name):
 df.to_csv(root/(name+'.csv'),index=False,float_format='%.10f',encoding='utf-8-sig')
def when(sec):return (datetime(2026,12,1)+timedelta(seconds=float(sec))).isoformat(timespec='seconds')
def load(tag):
 p=Path(tag+'.npy')
 if not p.exists():
  a=read(tag)
  assert 'Mission run completed.' in Path(tag+'.run').read_text(errors='ignore')
  assert np.all(np.isfinite(a)) and a.shape[1]==10 and np.all(np.diff(a[:,0])>0)
  assert np.max(np.abs(np.linalg.norm(a[:,1:4],axis=1)-np.linalg.norm(a[:,7:10],axis=1)))<1.e-4
  np.save(p,a)
 return np.load(p,mmap_mode='r')
def spline(a,t,cols):
 ia,ib=np.searchsorted(a[:,0],t[[0,-1]])
 x=a[max(0,ia-18):ib+18]
 return make_interp_spline(x[:,0],x[:,cols],k=5)(t)
def stats(tag):
 a=load(tag)
 t,h=aps(a)
 # Refine radial zeros using a quintic interpolant of positions.
 v=np.linalg.norm(a[:,1:4],axis=1)
 radv=(a[:,1:4]*a[:,4:7]).sum(1)/v
 ix=np.flatnonzero((radv[:-1]<0)&(radv[1:]>=0))
 z=make_interp_spline(a[:,0],a[:,1:4],k=5)
 lo=a[ix,0].copy();hi=a[ix+1,0].copy()
 for _ in range(22):
  tm=(lo+hi)/2
  side=(z(tm)*z(tm,1)).sum(1)<0
  lo[side]=tm[side];hi[~side]=tm[~side]
 hp=np.linalg.norm(z(tm),axis=1)-1737.4
 ht=np.r_[v[0]-1737.4,hp,v[-1]-1737.4];tp=np.r_[0,tm,a[-1,0]]
 assert np.diff(tp).max()<2*86400
 np.save(tag+'.peri.npy',np.column_stack((tm/86400,hp)))
 m=ht.argmin()
 hrs=np.arange(0,a[-1,0]+1.e-3,3600.)
 r=z(hrs);vel=z(hrs,1)
 ang=np.cross(r,vel);n=np.cross([0,0,1],ang)
 ev=np.cross(vel,ang)/mu-r/np.linalg.norm(r,axis=1)[:,None]
 ecc=np.linalg.norm(ev,axis=1)
 aop=np.degrees(np.unwrap(np.arctan2((np.cross(n,ev)*ang).sum(1)/np.linalg.norm(ang,axis=1),(n*ev).sum(1))))
 def avg(x):
  b=np.cumsum(np.r_[0.,x])
  return ((b[672:]-b[:-672])/672)[::24]
 e=avg(ecc);w=avg(aop)
 if len(e)==0:e=w=np.array([np.nan])
 np.save(tag+'.mean.npy',np.column_stack((e,w)))
 return dict(tag=tag,days=a[-1,0]/86400,hmin=ht[m],hmax=hp.max(),min_day=tp[m]/86400,delta_e=np.ptp(e),delta_w=np.ptp(w),e28_low=e.min(),e28_high=e.max(),w28_low=w.min(),w28_high=w.max(),deviation_km=abs(hp-h).max())
def attributes(tag):
 f=Path(tag+'.json')
 if not f.exists():f.write_text(json.dumps(stats(tag)))
 return json.loads(f.read_text())
@njit(cache=True)
def pair_min(a,b):
 d0=1.e24;j0=0;f0=0.
 for j in range(len(a)-1):
  x=a[j,0]-b[j,0];y=a[j,1]-b[j,1];z=a[j,2]-b[j,2]
  ds=x*x+y*y+z*z
  if ds>(d0**.5+310.)**2:continue
  u=a[j+1,0]-b[j+1,0]-x;v=a[j+1,1]-b[j+1,1]-y;w=a[j+1,2]-b[j+1,2]-z
  f=min(1.,max(0.,-(x*u+y*v+z*w)/(u*u+v*v+w*w+1.e-24)))
  d=(x+f*u)**2+(y+f*v)**2+(z+f*w)**2
  if d<d0:d0=d;j0=j;f0=f
 return d0**.5,(j0+f0)*60
def refine(a,b,sec,t0,t1):
 def poly(x):
  i=np.searchsorted(x[:,0],sec)
  z=x[max(i-16,0):i+16]
  return make_interp_spline(z[:,0]-sec,z[:,1:4],k=5)
 c,d=poly(a),poly(b)
 def dist(s):return np.linalg.norm(c(s)-d(s))
 res=minimize_scalar(dist,bounds=(max(-120.,t0-sec),min(120.,t1-sec)),method='bounded')
 return min((dist(0),sec),(res.fun,sec+res.x))
def longest(mask):
 x=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
 if len(x)==0:return 0
 return (x[:,1]-x[:,0]).max()
def evaluate(name,tags):
 Path(name).mkdir(exist_ok=True)
 rows=[attributes(tag) for tag in tags]
 alt=pd.DataFrame(rows);save(alt,name+'/orbits')
 print(name,alt[['tag','days','hmin','hmax','delta_e','delta_w']].round(4).to_string(index=False),flush=True)
 if alt.days.min()<3653-1.e-7:
  print(name,'early termination',alt.days.min(),flush=True);return
 N=3653*1440+1
 aa=[load(s) for s in tags]
 vs=np.empty(N,'u1');ok=np.empty(N,bool);p10=np.empty(N,bool);vv=np.empty(N);gg=np.empty(N)
 close=[]
 for yr in range(1,11):
  for d in range(YEARS[yr-1],YEARS[yr],35):
   end=min(d+35,YEARS[yr]);sl=slice(d*1440,end*1440+1);t=np.arange(sl.start,sl.stop)*60.
   P=np.array([spline(a,t,slice(7,10)) for a in aa])
   H=los(P)
   vis,v,p,g=dops(H,np.arange(8),C3)
   _,_,p0,g0=dops(H,np.arange(8),C0)
   vs[sl]=vis;ok[sl]=(g0<1e6);p10[sl]=p0<=10;vv[sl]=v;gg[sl]=g
   ix=np.arange(0,len(t),1259)
   Q=H[:,ix,:].transpose(1,0,2)
   good=g[ix]<1e6
   U=np.linalg.inv(Q[good].transpose(0,2,1)@Q[good]+C3)
   assert abs(np.sqrt(U.trace(axis1=1,axis2=2))-g[ix][good]).max()<1.e-4
   L=[]
   for i,j in itertools.combinations(range(8),2):
    est,sec=pair_min(P[i],P[j])
    L.append((est,sec+t[0],i,j))
   for est,sec,i,j in sorted(L):
    if est>max(15,min(L)[0]+1):break
    sep,ts=refine(aa[i],aa[j],sec,t[0],t[-1])
    close.append(dict(year=yr,start_day=d,s1=i+1,s2=j+1,est=est,sep_km=sep,sec=ts,UTC_est=when(ts)))
  print(name,yr,vs[YEARS[yr-1]*1440:YEARS[yr]*1440].min(),flush=True)
 df=pd.DataFrame(close)
 save(df,name+'/close')
 np.savez(name+'/minutes.npz',vs=vs,ok=ok,p10=p10,vv=vv,gg=gg)
 R=[]
 peri=np.concatenate([np.load(s+'.peri.npy') for s in tags])
 for kind,y in [('year',j) for j in range(1,11)]+[('total',j) for j in [1,5,10]]:
  lo=0 if kind=='total' else YEARS[y-1];hi=YEARS[y];sl=slice(lo*1440,hi*1440+1)
  s=vs[sl];a=ok[sl];g=gg[sl];v=vv[sl]
  k=g<1e6;h=peri[(peri[:,0]>lo)&(peri[:,0]<=hi),1];z=df[(df.start_day>=lo)&(df.start_day<hi)].sort_values('sep_km').iloc[0]
  R.append(dict(case=name,kind=kind,year=y,samples=len(s),hp_min=h.min(),sep=z.sep_km,pair=f'S{z.s1}-S{z.s2}',sat_min=s.min(),mean_sat=s.mean(),ge5=100*np.mean(s>=5),sat_avail=100*a.mean(),pdop10=100*p10[sl].mean(),max_gap_min=longest(~a),avail3=100*k.mean(),v50=np.median(v[k]),v95=np.percentile(v[k],95),g50=np.median(g[k]),g95=np.percentile(g[k],95),gmax=g[k].max()))
 out=pd.DataFrame(R)
 save(out,name+'/performance')
 print(out.iloc[-1].to_string(),flush=True)
if __name__=='__main__':
 evaluate('base',[f'base/s{j}' for j in range(1,9)])

