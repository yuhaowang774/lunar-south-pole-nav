import sys,os,math,re,subprocess,time,itertools,csv,concurrent.futures
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline,CubicHermiteSpline
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar,brentq
root=Path(__file__).resolve().parent
os.chdir(root)
ref=Path(os.getenv('ELFO_REF','D:/gmat_work/joint10'))
sim=Path(os.environ['SIM'])
exe=Path(os.getenv('GMAT_CONSOLE','D:/gmat-win-R2026a/bin/GmatConsole.exe'))
D=86400.
T=3653*D
mu=4902.800066
YEARS=np.array([0,365,731,1096,1461,1826,2192,2557,2922,3287,3653])
tags=pd.read_csv(ref/'solution/design.csv').label.to_list()
inputs=pd.read_csv(ref/'solution/errors.csv')
def save(a,file):
 p=Path(file);p.parent.mkdir(parents=True,exist_ok=True)
 pd.DataFrame(a).to_csv(p,index=False,encoding='utf-8-sig',float_format='%.12g')
def readnom(i):return np.load(ref/(tags[i-1]+'.npy'),mmap_mode='r')
def readerr(i,d):return np.load(ref/(('error' if d<4 else 'mc')+f'/d{d:02d}/s{i}.npy'),mmap_mode='r')
def spline(a,t,cols=slice(1,7)):
 t=np.atleast_1d(t)
 lo,hi=np.searchsorted(a[:,0],[min(t),max(t)])
 z=a[max(lo-15,0):hi+16]
 return make_interp_spline(z[:,0],z[:,cols],k=5)(t)
def run(name,body):
 p=Path(name)
 p.parent.mkdir(parents=True,exist_ok=True)
 src=p.with_suffix('.script')
 log=p.with_suffix('.run')
 if src.exists() and src.read_text()==body and log.exists() and 'Mission run completed.' in log.read_text(errors='ignore') and p.with_suffix('.txt').exists():return
 src.write_text(body,encoding='ascii')
 p.with_suffix('.npy').unlink(missing_ok=True)
 t0=time.time()
 with log.open('w') as f:
  ret=subprocess.run([exe,'-l',root/(name+'.log'),'-r',src.resolve()],cwd=exe.parent,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,timeout=3600,creationflags=getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
 if ret.returncode or 'Mission run completed.' not in log.read_text(errors='ignore'):raise RuntimeError(name+' '+log.read_text(errors='ignore')[-1300:])
 print(name,round(time.time()-t0,2),flush=True)
def template(name,i,draw,degree=32,tight=False):
 s=(ref/('error' if draw<4 else 'mc')/f'd{draw:02d}/s{i}.script').read_text().split('BeginMissionSequence;')[0]
 s=re.sub('ElfoReport.Filename = .*?;',f"ElfoReport.Filename = '{root.as_posix()}/{name}.txt';",s)
 s=s.replace('Degree = 32;',f'Degree = {degree};').replace('Order = 32;',f'Order = {degree};')
 if tight:s=s.replace('1e-10;','1e-11;').replace('MaxStep = 1500;','MaxStep = 900;')
 return s
def pool(f,jobs,n):
 with concurrent.futures.ThreadPoolExecutor(n) as th:
  for fut in concurrent.futures.as_completed([th.submit(f,x) for x in jobs]):fut.result()
def apo_data(i):
 a=readnom(i);v=(a[:,1:4]*a[:,4:7]).sum(1)
 k=np.where((v[:-1]>0)&(v[1:]<=0))[0]
 t=a[k,0]+(a[k+1,0]-a[k,0])*v[k]/(v[k]-v[k+1])
 t=np.round(t)
 x=spline(a,t)
 assert np.all(np.linalg.norm(x[:,:3],axis=1)>13000) and np.max(np.diff(t))<1.2*D
 np.save(f'apo{i}.npy',np.c_[t,x])
def vec(v):return ' '.join('%+.9g'%y for y in v)
def norm(x):return np.linalg.norm(x,axis=-1)
def noise(i,j,d,scale=1.):
 # 5 m, 0.1 mm/s OD per axis. 0.5% scale and 0.05 mm/s per-axis execution scatter.
 rng=np.random.default_rng(np.random.SeedSequence([20261223,i,int(j),d]))
 return rng.normal(size=6)*np.array([.005]*3+[1.e-7]*3)*scale,rng.normal()*0.005*scale,rng.normal(size=3)*5.e-8*scale
if __name__=='__main__':
 for i in range(1,9):apo_data(i)


