"""Recreate only the 31 distinct single-satellite trajectories used by the 11 finalists.
Use the project's original transfer of precision via family_NN.csv, including the extra orbits.
The 142,763-combination preliminary screen is kept unchanged.
"""
import argparse, os, sys, shutil, concurrent.futures
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--sim',type=Path,required=True)
p.add_argument('--work',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--jobs',type=int,default=8)
p.add_argument('--gmat',type=Path,default=Path('D:/gmat-win-R2026a/bin/GmatConsole.exe'))
a=p.parse_args()
sim,work,dest=[f.resolve() for f in [a.sim,a.work,a.out]]
src=sim/'optimization/joint_10y'
assert (src/'src/extra.py').exists() and a.gmat.is_file() and str(work).isascii() and a.jobs>0
if work.exists() and any(work.iterdir()) and not (work/'created_by_recheck.txt').exists():
    p.error('Use a new, empty ASCII-only working directory.')
os.environ.update(SIM=str(sim),ELFO_WORK=str(work/'geom'),GMAT_CONSOLE=str(a.gmat.resolve()),NUMBA_CACHE_DIR=str(work/'numba'),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
work.mkdir(parents=True,exist_ok=True)
(work/'created_by_recheck.txt').write_text('Temporary GMAT output for ten-year finalists.',encoding='ascii')
dest.mkdir(exist_ok=True,parents=True)
for f in list((src/'src').glob('*.py'))+[src/'src/template.txt']:
    shutil.copy2(f,work/f.name)
sys.path.insert(0,str(work))
import numpy as np, pandas as pd
import bank, probe, analyse as an
from common import EL,run,pool
from base import base
finals=pd.read_csv(src/'search/compare.csv')
catalogue=pd.read_csv(src/'search/catalogue.csv').set_index('id')
elements=pd.read_csv(src/'data/finalist_elements.csv')
labels=elements.label.drop_duplicates().tolist()
assert len(labels)==31 and len(finals)==11
families=sorted({int(t[-3:])//4 for t in labels if t.startswith('bank')}|{1,2,5,7})
probes=probe.gen()
ks=[3*j+k for j in families for k in range(3)]
pool(lambda k:run(f'probe/p{k:02d}',probes[k],deg=8,step=2100,tol=2e-10,days=220),ks,a.jobs)
orbits={f'bank/b{j:03d}':x for j,x in bank.build(families)}
for j,v in enumerate(base):
    orbits[f'base/s{j+1}']=v
def fam(j):
    return np.loadtxt(f'family_{j:02d}.csv',delimiter=',')
for k,j in [(1,2),(4,7)]:
    e,i,w,O,M=fam(j)[0]
    en=.773 if j%2 else .777
    i0,w0=probe.analytic(e,O,j//10)
    i1,w1=probe.analytic(en,O,j//10)
    orbits[f'extra/e{k:03d}']=[en,i+i1-i0+(.28 if j%2 else -.22),w+w1-w0+(.48 if j%2 else -.44),O,(M+30+j*24)%360]
e,i,w,O,M=fam(1)[0]
orbits['extra/e012']=[e,i,w,O,(M+45)%360]
for k,j in [(17,1),(18,5)]:
    e,i,w,O,M=fam(j)[0]
    orbits[f'extra/e{k:03d}']=[e-.01,i-.35,w-.6,O,(M+148)%360]
for t in labels:
    q=catalogue[catalogue.label==t].iloc[0]
    delta=np.abs(q[EL].to_numpy(float)-orbits[t]).max()
    assert delta < 5e-10,(t,delta)
print('Initial elements verified for',len(labels),'trajectories',flush=True)
def job(t):
    run(t,orbits[t])
    v=an.attributes(t)
    assert v['days']>=3653-1e-6
    return t
def process(row):
    tags=catalogue.loc[[int(k) for k in row.ids.split('-')]].label.tolist()
    assert tags==elements[elements.case==row.case].label.tolist()
    name=row.case
    if not Path(name+'/performance.csv').is_file():
        an.evaluate(name,tags)
    q=pd.read_csv(name+'/performance.csv').iloc[-1]
    f=pd.read_csv(name+'/orbits.csv')
    penalty=np.mean(.5*f.delta_e+.002*f.delta_w+.0007*np.maximum(0.,180.-f.hmin))
    v=np.load(name+'/minutes.npz')['vs']
    score=(q.v95+q.g95)/2+3*np.mean(v<5)+10*np.mean(v<4)+45*np.mean(v<3)+penalty+.015*max(0.,20.-q.sep)+.1*max(0,3-q.sat_min)+.4*max(0,2-q.sat_min)
    passed=(q.hp_min>=100 and q.sep>=10 and q.sat_min>=4 and q.v50<1.8 and q.g50<2.5)
    x=dict(case=name,planes=row.planes,passes=passed,J=score,J_archive=row.Jfull,J_difference=score-row.Jfull)
    for key in ['hp_min','sep','sat_min','ge5','v50','v95','g50','g95']:
        x[key]=q[key]
        x[key+'_difference']=q[key]-getattr(row,key)
    print('VERIFIED',name,x,flush=True)
    return x
(work/"solution").mkdir(exist_ok=True)
checks=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as propagator, concurrent.futures.ThreadPoolExecutor(max_workers=2) as checker:
    done={t:propagator.submit(job,t) for t in labels}
    for row in finals.itertuples():
        for t in elements[elements.case==row.case].label:
            done[t].result()
        checks.append(checker.submit(process,row))
    rows=[wk.result() for wk in checks]
allcases=pd.DataFrame(rows)
allcases.to_csv(dest/'nominal_check.csv',index=False,float_format='%.12g')
ok=allcases[allcases.passes].sort_values('J')
print(ok[['case','J','J_difference','ge5','sep','hp_min']].to_string(index=False))
assert len(ok)==6 and ok.case.tolist()[:2]==['solution/rank_0','solution/rank_1']
assert allcases.J_difference.abs().max()<1e-7
print('PASS',flush=True)
