from config import *
def name_for(case,i):
 if case=='fallback' and i!=5:case='stress'
 if case=='stress' and i not in (5,8):case='hybrid1'
 if case.startswith('hybrid') and i not in (3,4,5):case={'hybrid1':'economy','hybrid2':'econ2','hybrid3':'econ3','hybrid50':'econ50'}[case]
 if case=='noavoid' and i not in (3,4,5):case='guard1'
 return case+f'/s{i}'
epoch=31375.500428638676
def short(name,t,id,injection=False):
 a=np.load(name+'.npy',mmap_mode='r')
 b=np.loadtxt(name+'.dv',ndmin=2)
 v=b[b[:,2]>0,0]
 k=max(0,np.searchsorted(a[:,0],t-2200.)-1)
 if injection:
  k=np.searchsorted(a[:,0],t-.01)
  assert abs(a[k,0]-t)<.02
 else:
  assert not np.any((v>a[k,0]-.01)&(v<t+60)),(name,t,v)
 state=a[k].copy()
 if injection:state[4:7]+=b[np.argmin(abs(b[:,0]-t)),3:6]
 lag=t-state[0]
 s=Path(name+'.script').read_text().split('Create ImpulsiveBurn')[0]
 s=s[:s.index('GMAT NavSat.DateFormat')]+f"""GMAT NavSat.DateFormat = A1ModJulian;
GMAT NavSat.Epoch = '{epoch+state[0]/D:.14f}';
GMAT NavSat.CoordinateSystem = MoonInertial;
GMAT NavSat.DisplayStateType = Cartesian;
"""+''.join(f'GMAT NavSat.{key} = {val:.16g};\n' for key,val in zip(['X','Y','Z','VX','VY','VZ'],state[1:7]))+s[s.index('GMAT NavSat.DryMass'):]
 s=re.sub('ElfoReport.Filename = .*?;',f"ElfoReport.Filename = '{root.as_posix()}/{id}.txt';",s)
 s=re.sub('MaxStep = .*?;','MaxStep = 1;',s).replace('InitialStepSize = 60;','InitialStepSize = 1;')
 length=int(a[k+1,0]-a[k,0])+5 if injection else int(lag)+300
 s+=f'BeginMissionSequence;\nPropagate MoonProp(NavSat) {{NavSat.ElapsedSecs = {length}}};\n'
 run(id,s)
 x=np.loadtxt(id+'.txt',skiprows=1)
 assert np.diff(x[:,0]).max()<1.0001
 cs=CubicHermiteSpline(x[:,0]-lag,x[:,1:4],x[:,4:7])
 if injection:
  sec=a[k+1,0]-t
  return dict(tag=name,epoch_s=t,after_s=sec,err_m=norm(cs(sec)-a[k+1,1:4])*1.e3,err_mmps=norm(cs(sec,1)-a[k+1,4:7])*1.e6)
 return cs
def check(case):
 r=pd.read_csv(case+'/metrics.csv').iloc[-1]
 result=[]
 for key,sec,ids,orig in [('altitude',r.alt_day*D,[r.alt_sat],r.min_alt_km),('miss',r.tca_day*D,[int(v[1:]) for v in r.pair.split('-')],r.sep_km)]:
  xs=[short(name_for(case,int(i)),sec,f'local/{case}_{key}_s{int(i)}') for i in ids]
  def h(t):
   return norm(xs[0](t)-xs[1](t)) if key=='miss' else norm(xs[0](t))-1737.4
  q=minimize_scalar(h,bounds=(-30,30),method='bounded')
  result.append(dict(case=case,event=key,orig_km=orig,new_km=q.fun,err_m=(q.fun-orig)*1.e3,shift_s=q.x))
 save(result,case+'/events.csv')
if __name__=='__main__':
 if 'impulse' in sys.argv:
  def spot(i):
   a=name_for('guard1',i)
   t=np.loadtxt(a+'.dv')[0,0]
   return short(a,t,f'local/imp_s{i}',True)
  with concurrent.futures.ThreadPoolExecutor(3) as p:save(list(p.map(spot,range(1,9))),'impulse.csv')
 else:
  for case in sys.argv[1:]:
   start=time.time()
   while not Path(case+'/metrics.csv').exists():
    if time.time()-start>4000:raise TimeoutError(case)
    time.sleep(6)
   check(case)

