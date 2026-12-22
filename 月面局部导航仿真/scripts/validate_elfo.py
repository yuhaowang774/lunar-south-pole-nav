"""Simultaneous 8-spacecraft reruns, independent step control and validation window."""
from pathlib import Path
import subprocess,hashlib,json,sys,itertools
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from gen_elfo_gmat import render,BASE,START
from gmat_bank import WORK,OUT,GMAT,run
from optimize_elfo import los,metrics,approach,C0,C3,dops,trajectories,N,B,H_FLOOR,SEP

def reference(tag,layout,e,days=56):
    script=WORK/(tag+'.script')
    log=WORK/(tag+'.out')
    report=WORK/(tag+'.txt')
    src=render(layout,report,START,days*86400,e)
    src=src.replace('MinStep = 60;', 'MinStep = 0.01;').replace('MaxStep = 60;', 'MaxStep = 300;')
    src=src.replace('StopIfAccuracyIsViolated = false;', 'StopIfAccuracyIsViolated = true;')
    original=script.read_text() if script.exists() else ''
    if not (original==src and report.exists() and log.exists() and 'Mission run completed.' in log.read_text(errors='replace')):
        script.write_text(src,encoding='ascii')
        with open(log,'w') as stream:
            subprocess.run([GMAT,'-l',WORK/(tag+'.log'),'-r',script],cwd=GMAT.parent,
                stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,timeout=900,check=True)
    txt=log.read_text(errors='replace')
    assert 'Mission run completed.' in txt and 'Accuracy settings will be violated' not in txt,txt[-1200:]
    a=np.loadtxt(report,skiprows=1)
    ts=a[:,0]
    assert ts[0]==0 and abs(ts[-1]-86400*days)<.001 and np.all(np.diff(ts)>0)
    t=np.arange(days*1440+1)*60
    return CubicSpline(ts,a[:,1:].reshape(-1,8,3))(t)

def validate(x):
    h=np.linalg.norm(x,axis=2)-1737.4
    z=dict(minAlt=h.min(),minDay=h.min(1).argmin()/1440)
    bad=np.flatnonzero(h.min(1)<=0)
    if bad.size:
        z.update(first_below_radius=bad[0]/1440)
        return z
    H=np.ascontiguousarray(los(x).transpose(1,0,2))
    z.update(metrics(H,range(8),True))
    z['sep_km']=min(approach(x[:,i],x[:,j]) for i,j in itertools.combinations(range(8),2))
    return z

def trials(e,robust=False):
    import concurrent.futures
    folder=OUT/(f'e{round(e*1000)}'+('_screened' if robust else ''))
    winners=pd.read_csv(folder/'by_plane.csv')
    def simulate(row):
        k=int(row.planes)
        tag=f'cert{round(e*1000)}_{k}'+('_screened' if robust else '')
        params=json.loads(row.layout)
        ref=reference(tag,params,e)
        z=validate(ref[:N]); hold=validate(ref[N-1:])
        delta=np.linalg.norm(ref[:N]-trajectories(e,params),axis=2)
        return dict(planes=k,layout=row.layout,**z,maxDiff_km=delta.max(),
                    **{'test_'+s:v for s,v in hold.items()})
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        rows=[]
        for z in pool.map(simulate,list(winners.itertuples())):
            print(z['planes'],z['minAlt'],z.get('score'),z['test_minAlt'],z.get('test_score'),z['maxDiff_km'],flush=True)
            rows.append(z)
            pd.DataFrame(rows).to_csv(folder/'validation.csv',index=False)

def baselines():
    rows=[]
    for r,tag in [(60,'base30'),(180,'check180')]:
        layout=[(a,m+off) for a,off in [(0,0),(r,45)] for m in range(0,360,90)]
        x=run(tag,layout,days=7,step=30)
        y=trajectories(.8,layout)[:7*1440+1]
        for interval,s in [(30,x),(60,y)]:
            h=np.linalg.norm(s,axis=2)-1737.4
            bad=np.flatnonzero(h.min(1)<=0)
            stop=int(bad[0])
            z=metrics(los(s[:86400//interval+1]).transpose(1,0,2).copy(),range(8),True)
            rows.append(dict(RAAN2=r,step_s=interval,first_below_radius_day=stop*interval/86400,
                satellite=1+int(h[stop].argmin()),**z))
    pd.DataFrame(rows).to_csv(OUT/'baseline_first_day.csv',index=False)
if __name__=='__main__':
    baselines()
    for arg in sys.argv[1:]:trials(float(arg))
