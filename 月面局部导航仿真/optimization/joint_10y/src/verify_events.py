from analyse import *
def local(tag,sec,task,epoch0):
 raw=load(tag)
 it=np.searchsorted(raw[:,0],sec-2200)
 z=raw[max(0,it-1)]
 lag=sec-z[0];stamp=epoch0+z[0]/86400
 out=root/'local';out.mkdir(exist_ok=True)
 f='local/'+task
 s=Path(tag+'.script').read_text()
 s=s[:s.index('GMAT NavSat.DateFormat')]+f"""GMAT NavSat.DateFormat = A1ModJulian;
GMAT NavSat.Epoch = '{stamp:.14f}';
GMAT NavSat.CoordinateSystem = MoonInertial;
GMAT NavSat.DisplayStateType = Cartesian;
"""+''.join(f'GMAT NavSat.{k} = {v:.16g};\n' for k,v in zip(['X','Y','Z','VX','VY','VZ'],z[1:7]))+s[s.index('GMAT NavSat.DryMass'):]
 s=re.sub(r"ElfoReport.Filename = .*?;",f"ElfoReport.Filename = '{root.as_posix()}/{f}.txt';",s)
 s=re.sub(r'MaxStep = [^;]+;','MaxStep = 1;',s)
 s=s.replace('InitialStepSize = 60;','InitialStepSize = 1;')
 s=s.replace('ElapsedSecs = 315619200,',f'ElapsedSecs = {int(lag)+2300},')
 assert '315619200' not in s
 Path(f+'.script').write_text(s)
 with Path(f+'.run').open('w') as g:
  subprocess.run([GMAT,'-l',root/(f+'.log'),'-r',root/(f+'.script')],cwd=GMAT.parent,stdin=subprocess.DEVNULL,stdout=g,stderr=subprocess.STDOUT,timeout=80)
 assert 'Mission run completed.' in Path(f+'.run').read_text(errors='ignore')
 a=read(f)
 assert np.diff(a[:,0]).max()<1.0001 and np.linalg.norm(z[1:4]-a[0,1:4])<.0001
 return CubicHermiteSpline(a[:,0]-lag,a[:,1:4],a[:,4:7])
def cases(dir):
 f=pd.read_csv(dir+'/close.csv').sort_values('sep_km').iloc[0];h=pd.read_csv(dir+'/orbits.csv')
 z=h.sort_values('hmin').iloc[0]
 return [(dir,f.sec,h.iloc[int(f.s1)-1].tag,h.iloc[int(f.s2)-1].tag,f.sep_km),(dir,z.min_day*86400,z.tag,'',z.hmin)]
def confirm(args):
 name,t,q,b,original=args
 case=name.replace('/','-')+('_pair' if b else '_hp')
 first=local(q,t,case+'1',31375.500428638676)
 if b:second=local(b,t,case+'2',31375.500428638676)
 def dist(dt):
  if b:return np.linalg.norm(first(dt)-second(dt))
  return np.linalg.norm(first(dt))-1737.4
 r=minimize_scalar(dist,bounds=(-40,40),method='bounded')
 return dict(case=name,kind='pair' if b else 'altitude',a=q,b=b,utc_est=when(t+r.x),original_km=original,local_km=r.fun,delta_m=1000*(r.fun-original))
if __name__=='__main__':
 targets=sys.argv[1:]
 results=[]
 for name in targets:
  if name=='winner':name=Path('solution/winner.txt').read_text()
  if not Path(name+'/performance.csv').exists():continue
  for c in cases(name):
   r=confirm(c)
   results.append(r); print(r,flush=True)
 save(pd.DataFrame(results),'events_'+targets[0].replace('/','-'))
