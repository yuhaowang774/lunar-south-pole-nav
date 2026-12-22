from analyse import *
srate=0.100 # 100 m per component in km
vrate=.000100 # 0.1 m/s per component in km/s
LONG=3
def inputs(g='solution',n=24):
 design=pd.read_csv(g+'/design.csv')
 x0=np.stack([load(tag)[0,1:7] for tag in design.label])
 rng=np.random.default_rng(20261222)
 noise=rng.standard_normal((n,8,6))*np.array([srate]*3+[vrate]*3)
 rows=[]
 for j in range(n):
  for k in range(8):
   rows.append([j+1,k+1,*(noise[j,k]*1000),*(x0[k]+noise[j,k])])
 save(pd.DataFrame(rows,columns=['draw','sat','dx_m','dy_m','dz_m','dvx_mps','dvy_mps','dvz_mps','x_km','y_km','z_km','vx_kps','vy_kps','vz_kps']),g+'/errors')
 return design,x0,noise
def one(job):
 tag,x,d,deg,tol,step,*exact=job
 run(tag,x,deg=deg,days=d,tol=tol,step=step,exact=(exact[0] if exact else None),srp=not tag.startswith("no_srp/"))
 a=load(tag);assert abs(a[0,0])<1.e-6
 if len(x)==6:assert np.max(np.abs(a[0,1:7]-x))<1.e-6
def tasks(group='solution',kind='long',n=24):
 design,x0,noise=inputs(group,n)
 jobs=[]
 if kind=='long':
  # First three independent draws propagated for the entire ten-year span.
  for draw in range(LONG):
   for j in range(8):jobs.append((f'error/d{draw+1:02d}/s{j+1}',x0[j]+noise[draw,j],3653,32,1e-10,1500))
 if kind=='off':
  for j in range(8):jobs.append((f'no_srp/s{j+1}',design[EL].to_numpy()[j],3653,32,1e-10,1500,design.label[j]))
 if kind=='higher':
  for j in range(8):jobs.append((f'higher/s{j+1}',design[EL].to_numpy()[j],3653,50,1e-10,1500,design.label[j]))
 if kind=='tight':
  for j in range(8):jobs.append((f'tight/s{j+1}',design[EL].to_numpy()[j],3653,32,1e-11,900,design.label[j]))
 if kind=='mc':
  for draw in range(LONG,n):
   for j in range(8):jobs.append((f'mc/d{draw+1:02d}/s{j+1}',x0[j]+noise[draw,j],56,32,1e-10,1500))
 return jobs
def mc_summary(design,n):
 rows=[]
 for case in range(n+1):
  if case==0:tags=list(design.label)
  else:tags=[('error' if case<=LONG else 'mc')+f'/d{case:02d}/s{j+1}' for j in range(8)]
  raw=[load(s) for s in tags]
  assert all(a[-1,0]>=56*86400-.01 for a in raw)
  t=np.arange(80641)*60.
  z=np.array([spline(a,t,slice(7,10)) for a in raw])
  h=los(z);ids=np.arange(8)
  vis,v,p,g=dops(h,ids,C3);_,_,_,g0=dops(h,ids,C0)
  min_d=1.e9;idx=''
  for i,j in itertools.combinations(range(8),2):
   dist,tm=pair_min(z[i],z[j])
   d,best=refine(raw[i],raw[j],tm,t[0],t[-1])
   if d<min_d:min_d=d;idx=f'S{i+1}-S{j+1}'
  rows.append(dict(draw=case,min_height_60s=(np.linalg.norm(z,axis=2).min()-1737.4),min_sep=min_d,pair=idx,minSat=int(vis.min()),ge5=100*np.mean(vis>=5),sat_avail=100*np.mean(g0<1e6),avail3=100*np.mean(g<1e6),v50=np.median(v),v95=np.percentile(v,95),g50=np.median(g),g95=np.percentile(g,95)))
 save(pd.DataFrame(rows),'mc_summary')
def verify(kind,group='solution',n=24):
 if kind=='long':
  for draw in range(1,LONG+1):
   name=f'error/d{draw:02d}'
   evaluate(name,[f'{name}/s{j+1}' for j in range(8)])
 if kind=='higher':
  evaluate('higher',[f'higher/s{j}' for j in range(1,9)])
 if kind=='tight':evaluate('tight',[f'tight/s{j}' for j in range(1,9)])
 if kind=='off':evaluate('no_srp',[f'no_srp/s{j}' for j in range(1,9)])
 if kind=='mc':mc_summary(pd.read_csv(group+'/design.csv'),n)
if __name__=='__main__':
 kind=sys.argv[1]
 if kind=='all':
  jobs=tasks(kind='higher')+tasks(kind='long')+tasks(kind='tight')+tasks(kind='off')+tasks(kind='mc')
  with concurrent.futures.ThreadPoolExecutor(int(sys.argv[2])) as ex:
   tasks_future=[ex.submit(one,j) for j in jobs]
   for task in tasks_future[:8]:task.result()
   verify('higher')
   for task in tasks_future[8:8+LONG*8]:task.result()
   verify('long')
   for task in tasks_future[8+LONG*8:16+LONG*8]:task.result()
   verify('tight')
   for task in tasks_future[16+LONG*8:]:task.result()
   verify('mc')
   verify('off')
 elif kind=='post':
  for k in ['long','higher','tight','mc','off']:verify(k)
 else:
  pool(one,tasks(kind=kind),int(sys.argv[2]))
  verify(kind)
