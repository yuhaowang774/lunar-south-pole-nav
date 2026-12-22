import os,subprocess,time,re,math,concurrent.futures,sys,numpy as np, pathlib
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
SOURCE=(root/'template.txt').read_text()
GMAT=Path(os.getenv('GMAT_CONSOLE','D:/gmat-win-R2026a/bin/GmatConsole.exe'))
SIM=Path(os.environ.get('SIM',str(root.parents[1])))
if not (SIM/'scripts/site_geometry.py').exists():raise FileNotFoundError('Set SIM to the project simulation directory')
YEARS=[0,365,731,1096,1461,1826,2192,2557,2922,3287,3653]
EL=['ECC','INC','AOP','RAAN','M']
mu=4902.800066
def TA(e,M):
 m=np.radians(M)
 E=m
 for _ in range(15): E-=(E-e*np.sin(E)-m)/(1-e*np.cos(E))
 return np.degrees(2*np.arctan2(np.sqrt(1+e)*np.sin(E/2),np.sqrt(1-e)*np.cos(E/2)))%360
def script(tag,x,deg=32,srp=True,days=3653,step=1500,tol=1e-10,field='grgm900c.cof',mass=250,area=5,cr=1.4,exact=None):
 s=SOURCE.replace('ELFO_11','NavSat').replace('LP165P.cof',field)
 s=s.replace('Create ForceModel',f"GMAT NavSat.DryMass = {mass};\nGMAT NavSat.SRPArea = {area};\nGMAT NavSat.Cr = {cr};\n\nCreate ForceModel")
 if len(x)==5:
  e,i,w,O,M=x
  for k,v in zip(['ECC','INC','AOP','RAAN','TA'],[e,i,w,O,TA(e,M)]): s=re.sub(r'NavSat\.'+k+r' = .*?;',f'NavSat.{k} = {v:.14f};',s)
  if exact:
   # Copy exact GMAT initial osculating elements, avoiding any roundoff in CSV transfers.
   raw=Path(exact+'.script').read_text()
   for k in ['SMA','ECC','INC','RAAN','AOP','TA']:
    key=r'NavSat\.'+k+r' = .*?;'
    s=re.sub(key,re.search(key,raw).group(),s)
 else:
  assert len(x)==6
  s=s[:s.index('GMAT NavSat.DisplayStateType')]+'GMAT NavSat.DisplayStateType = Cartesian;\n'+''.join(f'GMAT NavSat.{k} = {v:.16g};\n' for k,v in zip(['X','Y','Z','VX','VY','VZ'],x))+s[s.index('GMAT NavSat.DryMass'):]
 if srp:s=s.replace('SRP = Off;','SRP = On;\nGMAT MoonFM.SRP.Flux = 1361;')
 s=s.replace('Degree = 20;',f'Degree = {deg};').replace('Order = 20;',f'Order = {deg};')
 s=s.replace('MaxStep = 300;',f'MaxStep = {step};').replace('9.999999999999999e-12',str(tol))
 s=s.replace('315619200,',str(int(days*86400))+',').replace('Precision = 14;','Precision = 16;')
 return re.sub(r"ElfoReport.Filename = .*?;",f"ElfoReport.Filename = '{root.as_posix()}/{tag}.txt';",s)
def run(tag,x,**kw):
 file=root/(tag+'.script')
 file.parent.mkdir(exist_ok=True,parents=True)
 prog=script(tag,x,**kw)
 log=root/(tag+'.run')
 if file.exists() and file.read_text()==prog and log.exists() and 'Mission run completed.' in log.read_text(errors='ignore') and (root/(tag+'.txt')).exists():return
 for suffix in ['.npy','.peri.npy','.mean.npy','.json','.processed','.xyz.npy','.H.npy','.visible.npy']:
  (root/(tag+suffix)).unlink(missing_ok=True)
 file.write_text(prog,encoding='ascii')
 t=time.time()
 with log.open('w') as f:
  ret=subprocess.run([GMAT,'-l',root/(tag+'.log'),'-r',file],cwd=GMAT.parent,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,timeout=4500,creationflags=getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
 out=log.read_text(errors='ignore')
 if ret.returncode!=0 or 'Mission run completed.' not in out:raise RuntimeError(tag+' '+out[-1350:])
 print(tag, 'sec',round(time.time()-t,2),'MB',round((root/(tag+'.txt')).stat().st_size*1e-6,2),flush=True)
def pool(fun,jobs,threads=8):
 with concurrent.futures.ThreadPoolExecutor(threads) as p:list(p.map(fun,jobs))
if __name__=='__main__':
 def test(x):
  d,step,tol=x
  run(f'test/b{d}_{step}',[.74,59,89,210,45],deg=d,step=step,tol=tol,days=55)
 pool(test,[(8,2100,1e-10),(32,1800,1e-10),(40,1500,1e-11),(60,1200,1e-11),(32,800,1e-11),(32,2400,1e-9),(24,2400,1e-10),(12,1800,1e-11)])
