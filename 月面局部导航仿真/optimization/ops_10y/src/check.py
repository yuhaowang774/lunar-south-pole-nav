from config import *
from events import windows,local
sys.path.insert(0,str(sim/'scripts'))
from optimize_elfo import los,dops,C0,C3
from datetime import datetime,timedelta
def stamp(sec):return (datetime(2026,12,1)+timedelta(seconds=float(sec))).isoformat(timespec='seconds')
def tag(case,i):
 if case=='fallback' and i!=5:case='stress'
 if case=='stress' and i not in (5,8):case='hybrid1'
 if case.startswith('hybrid') and i not in (3,4,5):case={'hybrid1':'economy','hybrid2':'econ2','hybrid3':'econ3','hybrid50':'econ50'}[case]
 return f"{'guard1' if case=='noavoid' and i not in [3,4,5] else case}/s{i}"
def ready(case):
 return all(Path(t+'.run').exists() and 'Mission run completed.' in Path(t+'.run').read_text(errors='ignore') for t in [tag(case,i) for i in range(1,9)])
def data(name):
 f=Path(name+'.npy')
 if not f.exists():
  a=np.loadtxt(name+'.txt',skiprows=1)
  assert len(a)>100000 and a.shape[1]==10 and np.isfinite(a).all()
  assert abs(a[0,0])<.001 and abs(a[-1,0]-T)<.01 and np.diff(a[:,0]).min()>0,(name,a[-1,0],np.diff(a[:,0]).min())
  assert np.max(abs(norm(a[:,1:4])-norm(a[:,7:10])))<.0001
  tmp=f.with_suffix(f'.{os.getpid()}.tmp.npy')
  np.save(tmp,a)
  try:tmp.rename(f)
  except FileExistsError:tmp.unlink()
  except PermissionError:
   if not f.is_file():raise
   tmp.unlink()
 return np.load(f,mmap_mode='r')
def dx(name):
 v=np.loadtxt(name+'.dv',ndmin=2)
 assert abs(v[:,0]-(v[:,1]-31375.500428638676)*D).max()<.02
 assert (np.diff(v[:,0])>0).all()
 return v
def maneuver_indices(a,b):
 dt=b[:,0];p=np.searchsorted(a[:,0],dt-.01)
 assert abs(a[p,0]-dt).max()<.02
 return p
def log(case,i,a,b):
 m=norm(b[:,3:6])*1e3
 assert np.array_equal(b[:2,2],[1,2])
 p=maneuver_indices(a,b)
 # verify that first output after each firing follows the measured change in velocity
 err=[]
 for k,q in zip(p,b):
  sl=a[k+1:k+9]
  refv=make_interp_spline(sl[:,0]-a[k,0],sl[:,4:7],k=6)(0.)
  err.append(norm(refv-a[k,4:7]-q[3:6])*1e6)
 return [dict(case=case,sat=i,day=t/D,UTC=stamp(t),mode=int(j),dv_mps=u,vx_mps=x*1e3,vy_mps=y*1e3,vz_mps=z*1e3,lead_s=h,energy_km2ps2=energy,target_s=w,command_mms=c*1e6,check_mms=e) for (t,_,j,x,y,z,h,energy,w,c),u,e in zip(b,m,err)]
def peri(a,p):
 lo=np.r_[0,p];hi=np.r_[p,len(a)-1]
 out=[]
 for x,y in zip(lo,hi):
  z=a[x:y+1];r=z[:,1:4];v=z[:,4:7]
  prod=(r*v).sum(1)
  k=np.flatnonzero((prod[:-1]<0)&(prod[1:]>=0))
  if len(k)==0:continue
  f=make_interp_spline(z[:,0],r,k=5)
  l=z[k,0].copy();h=z[k+1,0].copy()
  for _ in range(20):
   t=(l+h)/2
   side=(f(t)*f(t,1)).sum(1)<0
   l[side]=t[side];h[~side]=t[~side]
  out.extend(zip(t,norm(f(t))-1737.4))
 out.extend(zip(a[lo,0],norm(a[lo,1:4])-1737.4))
 out.append((a[-1,0],norm(a[-1,1:4])-1737.4))
 return np.array(out)
def piece(a,p,t):
 # Split the position interpolant at velocity discontinuities. Position is continuous.
 ix=np.searchsorted(a[p,0],t[[0,-1]])
 cuts=np.r_[0,p,len(a)-1]
 local=np.r_[0,np.searchsorted(t,a[p[ix[0]:ix[1]],0]),len(t)]
 out=np.empty((len(t),3))
 for k,(x,y) in enumerate(zip(local,local[1:]),ix[0]):
  if x==y:continue
  out[x:y]=spline(a[cuts[k]:cuts[k+1]+1],t[x:y],slice(7,10))
 return out
def longest(mask):
 x=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
 return int((x[:,1]-x[:,0]).max()) if len(x) else 0
def evaluate(case):
 tags=[tag(case,i) for i in range(1,9)]
 aa=[data(t) for t in tags];bb=[dx(t) for t in tags]
 burns=pd.DataFrame([row for i,(a,b) in enumerate(zip(aa,bb),1) for row in log(case,i,a,b)])
 save(burns,case+'/burns.csv')
 pp=[maneuver_indices(a,b[b[:,2]>0]) for a,b in zip(aa,bb)]
 alts=[]
 for i,(a,p) in enumerate(zip(aa,pp),1):
  z=peri(a,p)
  assert np.max(np.diff(np.sort(z[:,0])))<2*D
  alts+= [dict(sat=i,t=t,h=h) for t,h in z]
 alt=pd.DataFrame(alts)
 N=3653*1440+1
 cnt=np.empty(N,'u1');ok=np.empty(N,bool);p10=np.empty(N,bool);vs=np.empty(N);gs=np.empty(N)
 close=[]
 for yr in range(1,11):
  for d in range(YEARS[yr-1],YEARS[yr],35):
   end=min(d+35,YEARS[yr]);sl=slice(d*1440,end*1440+1);ts=np.arange(sl.start,sl.stop)*60.
   P=np.array([piece(a,p,ts) for a,p in zip(aa,pp)])
   H=los(P)
   vis,v,p,g=dops(H,np.arange(8),C3)
   _,_,p0,g0=dops(H,np.arange(8),C0)
   cnt[sl]=vis;ok[sl]=(g0<1e6);p10[sl]=p0<=10;vs[sl]=v;gs[sl]=g
   assert np.all(g<1e6)
   for i,j in itertools.combinations(range(8),2):
    candidates=windows(P[i],P[j],130.)
    last=-1e8
    for s in candidates:
     sec=s+ts[0]
     if sec<last+90:continue
     rr=local(aa[i],aa[j],sec)
     last=rr['t']
     if abs(last-sec)>119.9:continue
     if rr['distance']<125.:
      close.append(dict(case=case,i=i+1,j=j+1,UTC=stamp(last),**rr))
  print(case,yr,flush=True)
 c=pd.DataFrame(close).sort_values('distance')
 c=c.drop_duplicates(['i','j','UTC'])
 save(c,case+'/close.csv')
 R=[]
 for kind,yr in [('annual',y) for y in range(1,11)]+[('total',y) for y in (1,5,10)]:
  l=0 if kind=='total' else YEARS[yr-1];h=YEARS[yr]
  sl=slice(l*1440,h*1440+1)
  v,g,n=vs[sl],gs[sl],cnt[sl]
  q=c[(c.t>=l*D)&(c.t<h*D)].iloc[0]
  z=alt[(alt.t>=l*D)&(alt.t<h*D)].sort_values('h').iloc[0]
  b=burns[(burns.day>=l)&(burns.day<h)]
  dv=b.groupby('sat').dv_mps.sum()
  R.append(dict(case=case,kind=kind,year=yr,samples=len(n),min_alt_km=z.h,alt_sat=int(z.sat),alt_day=z.t/D,sep_km=q.distance,pair=f'S{q.i}-S{q.j}',tca_day=q.t/D,sat_min=n.min(),ge5=np.mean(n>=5)*100,under4=int((n<4).sum()),sat_avail=ok[sl].mean()*100,pdop10=p10[sl].mean()*100,maxgap=longest(~ok[sl]),v50=np.median(v),g50=np.median(g),v95=np.percentile(v,95),g95=np.percentile(g,95),dv_mean=dv.mean(),dv_max=dv.max(),burns=(b['mode']>0).sum(),n_ca=(b['mode']==4).sum(),lead_max=abs(b.lead_s).max()))
 save(pd.DataFrame(R),case+'/metrics.csv')
 print(R[-1],flush=True)
if __name__=='__main__':
 for case in sys.argv[1:]:
  if Path(case+'/metrics.csv').exists():continue
  start=time.time()
  while not ready(case):
   if time.time()-start>4200:raise TimeoutError(case)
   time.sleep(8)
  evaluate(case)

