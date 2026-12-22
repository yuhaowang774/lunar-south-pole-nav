from optimize import *
cfg=parameters('cheap')
def name(d,i):
 return f'init_mc/d{d:02d}/s{i}' if d>=4 else f'guard{d}/s{i}'
def arc(pair):
 d,i=pair
 z=name(d,i)
 run(z,make(z,i,d,cycle=28,band=4,days=2,settings=cfg[i]))
 v=np.loadtxt(z+'.dv',ndmin=2)
 assert v.shape==(2,10) and np.array_equal(v[:,2],[1,2])
def collect():
 rec=[]
 for i in range(1,9):
  a,b=cfg[i];t=(a+b)*3600
  goal=spline(readnom(i),[t])[0]
  for d in range(1,25):
   z=name(d,i)
   v=np.loadtxt(z+'.dv',ndmin=2)[:2]
   m=norm(v[:,3:6])*1000
   assert abs(v[1,0]-t)<.01
   p=np.loadtxt(z+'.txt',skiprows=1,max_rows=2500)
   assert np.max(abs(p[0]-readerr(i,d)[0]))<1e-5
   k=np.argmin(abs(p[:,0]-t))
   assert abs(p[k,0]-t)<.01
   r=p[k,1:7].copy()
   r[3:]+=v[1,3:6]
   pred=choices.query('sat==@i and draw==@d and start==@a and coast==@b').iloc[0]
   rec.append(dict(sat=i,draw=d,first_h=a,second_h=a+b,dv1=m[0],dv2=m[1],total=m.sum(),predicted=pred.dv,post_m=norm(r[:3]-goal[:3])*1.e3,post_mmps=norm(r[3:]-goal[3:])*1.e6))
 save(rec,'initial_gmat.csv')
 print(pd.DataFrame(rec).describe().to_string(),flush=True)
if __name__=='__main__':
 if 'collect' not in sys.argv:pool(arc,[(d,i) for d in range(4,25) for i in range(1,9)],2)
 while not Path('guard3/metrics.csv').exists():time.sleep(10)
 collect()

