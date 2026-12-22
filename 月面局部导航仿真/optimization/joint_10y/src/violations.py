"""Find detected 10 km threshold crossings in the 6 long injection cases, with the first under-four minute."""
from analyse import *
@njit(cache=True)
def nearby(a,b):
 rec=[]
 for k in range(len(a)-1):
  x=a[k,0]-b[k,0];y=a[k,1]-b[k,1];z=a[k,2]-b[k,2]
  if x*x+y*y+z*z>330**2:continue
  u=a[k+1,0]-b[k+1,0]-x;v=a[k+1,1]-b[k+1,1]-y;w=a[k+1,2]-b[k+1,2]-z
  f=min(1.,max(0.,-(x*u+y*v+z*w)/(u*u+v*v+w*w+1e-24)))
  if (x+u*f)**2+(y+v*f)**2+(z+w*f)**2<15**2:rec.append((k+f)*60.)
 return rec
def firstcross(folder):
 tags=list(pd.read_csv(folder+'/orbits.csv').tag)
 data=[load(t) for t in tags]
 vs=np.load(folder+'/minutes.npz')['vs']
 u=np.flatnonzero(vs<4)
 first=float(u[0]*60) if len(u) else np.nan
 row=dict(case=folder,below4_samples=len(u),below3_samples=int((vs<3).sum()),below4_day=first/86400,below4_UTC=when(first) if len(u) else '',closest_entry_day=np.nan,entry_UTC='',entry_pair='',first_pass_min_km=np.nan)
 for day in range(0,3653,35):
  t=np.arange(day*1440,min(3653,day+35)*1440+1)*60.
  p=np.stack([spline(a,t,slice(1,4)) for a in data])
  rec=[]
  for i,j in itertools.combinations(range(8),2):
   for dt in nearby(p[i],p[j]):
    sec=dt+t[0]
    d,tm=refine(data[i],data[j],sec,0,315619200.)
    if d>=10:continue
    def fun(t0):
     tm1=np.array([t0])
     return np.linalg.norm(spline(data[i],tm1,slice(1,4))-spline(data[j],tm1,slice(1,4)))-10.
    stretch=60
    while tm>stretch and fun(tm-stretch)<0:stretch*=2
    left=max(0.,tm-stretch)
    start=brentq(fun,left,tm) if fun(left)>0 else left
    rec.append((start,i,j,d))
  if rec:
   t0,i,j,d=min(rec)
   row.update(closest_entry_day=t0/86400,entry_UTC=when(t0),entry_pair=f'S{i+1}-S{j+1}',first_pass_min_km=d)
   break
 assert bool(rec)==(pd.read_csv(folder+'/performance.csv').iloc[-1].sep<10)
 print(row,flush=True)
 return row
if __name__=='__main__':
 rows=[]
 for group in ['error','alt_error']:
  for j in range(1,4):
   x=group+f'/d{j:02d}';deadline=time.time()+3600
   while not Path(x+'/performance.csv').exists():
    if time.time()>deadline:raise TimeoutError(x)
    time.sleep(10)
   rows.append(firstcross(x))
   save(pd.DataFrame(rows),'first_crossings')

