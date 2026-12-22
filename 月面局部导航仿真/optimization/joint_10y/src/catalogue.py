from analyse import *
# One-point catalogue shared by every constellation. All data at identical absolute times.
seed=20261201
N=3653*1440+1
sample=np.random.default_rng(seed).choice(N,size=48000,replace=False)
def constellation():
 out=[]
 for j in range(20):
  x=np.loadtxt(f'family_{j:02d}.csv',delimiter=',')
  for k,row in enumerate(x):out.append((f'bank/b{j*4+k:03d}',*row))
 for j,row in enumerate(base):out.append((f'base/s{j+1}',*row))
 if Path('extra.csv').exists():
  for j,row in enumerate(np.loadtxt('extra.csv',delimiter=',',ndmin=2)):out.append((f'extra/e{j:03d}',*row))
 df=pd.DataFrame(out,columns=['label',*EL])
 df['plane']=df.groupby(['INC','RAAN'],sort=False).ngroup()
 return df
def processed(tag):
 return Path(tag+'.processed').exists()
def prepare(tag):
 if processed(tag):return
 st=attributes(tag)
 if st['days']>3652.99999 and st['hmin']>=100:
  a=load(tag)
  # 10 min cadence for pair prefilter, irregular times for LOS, 5 min masks for precise re-ranking.
  z=make_interp_spline(a[:,0],a[:,1:4],k=5)
  ti=np.arange(0,N,10)*60.
  r=z(ti)
  np.save(tag+'.xyz.npy',r.astype('f4'))
  z=make_interp_spline(a[:,0],a[:,7:],k=5)
  ix=np.argsort(sample)
  H=los(z(sample[ix]*60.))[np.argsort(ix)]
  np.save(tag+'.H.npy',H.astype('f4'))
  mask=np.empty((N-1)//5+1,np.uint8)
  for j in range(0,len(mask),36000):
   q=np.arange(j,min(len(mask),j+36000))*300.
   mask[j:j+len(q)]=los(z(q))[:,3]
  np.save(tag+'.visible.npy',mask)
  print(tag,'min h',round(st['hmin'],1),'swing',round(st['delta_e'],4),round(st['delta_w'],2),'vis',round(mask.mean(),4),flush=True)
 else:print(tag,'failed',st['days'],st['hmin'],flush=True)
 Path(tag+'.processed').touch()
@njit(cache=True)
def prox(a,b):
 # Try all consecutive 10 min segments. Retain approaches that could fall below 25 km or better than best chord.
 best=1.e15;tbest=0.
 possible=np.empty(len(a),np.int32);count=0
 for j in range(len(a)-1):
  x=a[j,0]-b[j,0];y=a[j,1]-b[j,1];z=a[j,2]-b[j,2]
  if x*x+y*y+z*z>3000**2 and best<1.e5:continue
  u=a[j+1,0]-b[j+1,0]-x;v=a[j+1,1]-b[j+1,1]-y;w=a[j+1,2]-b[j+1,2]-z
  f=min(1.,max(0.,-(x*u+y*v+z*w)/(u*u+v*v+w*w+1.e-25)))
  d=(x+f*u)**2+(y+f*v)**2+(z+f*w)**2
  if d<best:best=d;tbest=(j+f)*600.
  if d<40**2:
   possible[count]=j;count+=1
 return best**.5,tbest,possible[:count].copy()
def distances(tags):
 # Resolve 10 minute close passes with local interpolation on the actual GMAT times.
 zfile=Path('links.csv')
 if zfile.exists():
  prior=pd.read_csv(zfile);done=set(zip(prior.a,prior.b))
 else:done=set()
 pp={s:np.load(s+'.xyz.npy',mmap_mode='r') for s in tags}
 arr={s:load(s) for s in tags}
 with zfile.open('a',encoding='utf8') as f:
  if zfile.stat().st_size==0:f.write('a,b,chord_km,dist_km,day\n')
  for i,j in itertools.combinations(sorted(tags),2):
   if (i,j) in done:continue
   d,t,candidates=prox(pp[i],pp[j])
   if d<50:
    a,b=arr[i],arr[j]
    best=(1e9,-1)
    for sec in [t]+[float(u)*600+300 for u in candidates]:
     def poly(x):
      ix=np.searchsorted(x[:,0],sec)
      sub=x[max(ix-13,0):ix+13]
      return make_interp_spline(sub[:,0]-sec,sub[:,1:4],k=5)
     c=poly(a);r=poly(b)
     def fun(s):return np.linalg.norm(c(s)-r(s))
     z=minimize_scalar(fun,bounds=(max(-370.,-sec),min(370.,(N-1)*60.-sec)),method='bounded')
     best=min(best,(z.fun,z.x+sec))
     if best[0]<9.9:break
    dr,t=best
   else:dr=d
   f.write(f'{i},{j},{d:.7f},{dr:.7f},{t/86400:.7f}\n')
def update():
 df=constellation()
 res=[]
 for t in df.label:
  if not processed(t):
   f=Path(t+'.run')
   if not f.exists() or 'Mission run completed.' not in f.read_text(errors='ignore'):continue
   prepare(t)
  res.append(attributes(t))
 sel=df.join(pd.DataFrame(res).set_index('tag'),on='label')
 sel.index.name='id';sel.reset_index().to_csv('catalogue.new',index=False)
 os.replace('catalogue.new','catalogue.csv')
 good=sel[(sel.days>=3652.99999)&(sel.hmin>=100)]
 print('processed',len(res),'eligible',len(good),flush=True)
 distances(list(good.label))
 return len(res)==len(df)
if __name__=='__main__':
 while not update() and 'watch' in sys.argv:time.sleep(12)
