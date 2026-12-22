"""Propagate each (RAAN, mean anomaly) independently. No mutual forces in MoonFM."""
import os, subprocess, concurrent.futures, hashlib
from pathlib import Path
import numpy as np
from gen_elfo_gmat import render, ROOT, START

WORK = Path(os.getenv('ELFO_WORK','D:/gmat_work/elfo_body_v1'))
GMAT = Path(os.getenv('GMAT_CONSOLE','D:/gmat-win-R2026a/bin/GmatConsole.exe'))
OUT = ROOT/'optimization'
DAYS = 28
GRID = [(r,m) for r in range(0,360,30) for m in range(0,360,15)]
WORK.mkdir(parents=True,exist_ok=True)

def run(tag,layout,days=DAYS,epoch=START,ecc=0.8,step=60):
    script = WORK/(tag+'.script')
    report = WORK/(tag+'.txt')
    log = WORK/(tag+'.out')
    target = WORK/(tag+'.npy')
    src = render(layout,report,epoch,days*86400,ecc,step)
    key = hashlib.sha256(src.encode()).hexdigest()
    stamp = WORK/(tag+'.sha256')
    if stamp.exists() and target.exists() and stamp.read_text()==key:
        return np.load(target)
    script.write_text(src,encoding='ascii')
    with open(log,'w') as f:
        sub=subprocess.run([GMAT,'-l',WORK/(tag+'.log'),'-r',script],cwd=GMAT.parent,
            stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,timeout=600)
    if sub.returncode or 'Mission run completed.' not in log.read_text(errors='replace'):
        raise RuntimeError(log.read_text(errors='replace')[-1300:])
    a=np.loadtxt(report,skiprows=1)
    assert np.allclose(a[:,0],np.arange(days*86400//step+1)*step,atol=1e-4,rtol=0) and np.isfinite(a).all()
    x=a[:,1:].reshape(-1,len(layout),3).copy()
    np.save(target,x)
    stamp.write_text(key)
    return x


def key(e,r,off):
    return f'g{round(1000*e)}_{r:03}_{off:03}'

def group(params):
    e,r,off=params
    layout=[(r,m) for m in range(off,360,45)]
    x=run(key(*params),layout,ecc=e)
    h=np.linalg.norm(x,axis=2).min(0)-1737.4
    return params, np.round(h,1)

def build(groups):
    with concurrent.futures.ThreadPoolExecutor(int(os.getenv('GMAT_WORKERS',6))) as pool:
        for i,z in enumerate(pool.map(group,groups)):
            print(i+1,*z,flush=True)

PRIMARY=[(0.8,r,off) for r in range(0,360,30) for off in (0,15,30)]
DENSE=[(0.8,r,off) for r in range(195,301,15) if r%30 for off in (0,15,30)]
EXTRA=[(0.8,r,0) for r in (220,250,280)]
DENSE+=EXTRA
BACKUP=[(0.772,r,off) for r in range(0,360,30) for off in (0,15,30)]
if __name__=='__main__':
    build(PRIMARY+DENSE+BACKUP)

