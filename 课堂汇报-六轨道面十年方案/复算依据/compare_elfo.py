"""Compare 8 project ELFO initial orbits with 8 matched circular controls.

Example (in an empty, ASCII-only working folder, using this repository):
  python compare_elfo.py --sim <path-to-simulation> --gmat <path-to-GmatConsole.exe> --out <working-directory>
The reference starts on 2026-12-01 at 00:00 UTC. Samples are left endpoints,
so every date contributes 1440 points and no day-boundary point is duplicated.
The diagnostic circular constellation uses e=0 and the original mean argument of
latitude (omega + M). These orbits have no independent constellation optimization.
"""
from pathlib import Path
import argparse,concurrent.futures as cf,subprocess,re,os
import numpy as np,pandas as pd
from scipy.interpolate import CubicSpline

def configure():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--sim',required=True,type=Path)
    a.add_argument('--gmat',required=True,type=Path)
    a.add_argument('--out',required=True,type=Path)
    a.add_argument('--days',type=int,default=28)
    a.add_argument('--step',type=int,default=60)
    a.add_argument('--jobs',type=int,default=4)
    return a.parse_args()
def setfield(s,key,value):
    result,n=re.subn(re.escape(key)+r"\s*=\s*[^;]+;",f"{key} = {value};",s)
    if n!=1:raise ValueError((key,n))
    return result
def run(job):
    kind,row=job
    tag=kind+'_'+row.sat
    fld=out/'runs'/tag
    fld.mkdir(parents=True,exist_ok=True)
    src=(j/'gmat'/'nominal'/(row.sat+'.script')).read_text('ascii')
    earth=(kind=='ELFO' and row.sat=='S1')
    if earth:
        src=src.replace('NavSat.ElfoMoonFixed.Z};','NavSat.ElfoMoonFixed.Z, Earth.ElfoMoonFixed.X, Earth.ElfoMoonFixed.Y, Earth.ElfoMoonFixed.Z};')
    target=fld/'state.txt'
    prog=fld/'orbit.script'
    if kind=='circular':
        src=setfield(src,'NavSat.ECC','0.0')
        src=setfield(src,'NavSat.AOP','0.0')
        src=setfield(src,'NavSat.TA',f'{((row.AOP_deg+row.M_deg)%360):.14f}')
    src=setfield(src,'ElfoReport.Filename',"'"+target.as_posix()+"'")
    src=setfield(src,'MoonProp.InitialStepSize',min(60,options.step))
    src=setfield(src,'MoonProp.MaxStep',options.step)
    src=src.replace('NavSat.ElapsedSecs = 315619200,',f'NavSat.ElapsedSecs = {options.days*86400},')
    assert f'NavSat.ElapsedSecs = {options.days*86400},' in src
    # Reports and run logs stay inside the working directory.
    saved=fld/'console.out'
    if not (prog.exists() and prog.read_text('ascii')==src and target.exists() and saved.exists() and 'Mission run completed.' in saved.read_text(errors='replace')):
        prog.write_text(src,encoding='ascii')
        with saved.open('w') as log:
            process=subprocess.run([gmat,'-l',fld/'orbit.log','-r',prog],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,cwd=gmat.parent,timeout=600,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        log=saved.read_text(errors='replace')
        if process.returncode or 'Mission run completed.' not in log:
            raise RuntimeError(tag+'\n'+log[-1500:])
    raw=np.loadtxt(target,skiprows=1)
    ts=raw[:,0]
    assert ts[0]==0 and np.all(np.diff(ts)>0) and np.diff(ts).max()<=options.step+0.01 and abs(ts[-1]-options.days*86400)<0.01
    # Check that the circular case actually starts in the intended plane and phase.
    r,v=raw[0,1:4],raw[0,4:7]
    assert abs(np.linalg.norm(r)-row.a_km*(1-(row.e if kind=='ELFO' else 0)**2)/(1+(row.e if kind=='ELFO' else 0)*np.cos(np.deg2rad(row.TA_deg))))<1.e-5
    h=np.cross(r,v)
    iv=np.degrees(np.arccos(h[2]/np.linalg.norm(h)))
    assert abs(iv-row.i_deg)<1.e-6
    node=np.deg2rad(row.RAAN_deg)
    axis=np.array([np.cos(node),np.sin(node),0])
    perp=np.cross(h/np.linalg.norm(h),axis)
    u=np.arctan2(r@perp,r@axis)
    target_u=np.deg2rad(row.AOP_deg+(row.TA_deg if kind=='ELFO' else row.M_deg))
    assert abs(np.sin((u-target_u)/2))<1.e-6
    pos=CubicSpline(ts,raw[:,7:10])(timeline)
    if earth:
        # The 32,000 km geocentric bounding sphere encloses both systems' nominal orbits.
        geocentre=CubicSpline(ts,raw[:,10:13])(timeline)-site
        rng=np.linalg.norm(geocentre,axis=1)
        assert 345000<rng.min() and rng.max()<410000
        elev=np.degrees(np.arcsin((geocentre@up)/rng))
        half=np.degrees(np.arcsin(32000/rng))
        upper=elev+half
        print('Earth centre maximum altitude',float(elev.max()),'upper bound at P1',float(upper.max()),'minimum rim',float(horizon.min()),flush=True)
        rows=[]
        for h in range(options.days):
            t0=1440*h
            ii=t0+np.argmax(upper[t0:t0+1440])
            rows.append(dict(day=h+1,utc_minute_of_day=ii-t0,distance_to_earth_km=rng[ii],earth_centre_elevation_deg=elev[ii],radius_km=32000,cone_half_angle_deg=half[ii],max_upper_elevation_deg=upper[ii],min_horizon_deg=horizon.min()))
        pd.DataFrame(rows).to_csv(out/'earth_limit.csv',index=False,float_format='%.10f')
    los=pos-site
    x,y,z=(los@k for k in [east,north,up])
    az=np.degrees(np.arctan2(x,y))%360
    el=np.degrees(np.arctan2(z,np.hypot(x,y)))
    mask=horizon[(az*2).astype(int)%720]
    sky=el>mask
    south=pos[:,2]<0
    records=[]
    for i in range(options.days):
        sel=slice(1440*i,1440*(i+1))
        records.append(dict(case=kind,sat=row.sat,day=i+1,south_minutes=int(south[sel].sum()),visible_minutes=int(sky[sel].sum()),high45_minutes=int((el[sel]>45).sum())))
    print('OK',tag, 'mean visible hours per day',round(float(sky.mean()*24),4),flush=True)
    return (records,sky,south)
if __name__=='__main__':
    options=configure()
    j=options.sim.resolve()/'optimization'/'joint_10y'
    gmat=options.gmat.resolve()
    out=options.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if not out.as_posix().isascii(): raise ValueError('Use an ASCII-only GMAT output directory')
    elements=pd.read_csv(j/'elements.csv')
    geom=pd.read_csv(j/'data'/'site.csv').iloc[0]
    site=geom[['x_km','y_km','z_km']].to_numpy(float)
    horizon=pd.read_csv(j/'data'/'horizon.csv').horizon_deg.to_numpy()
    assert len(horizon)==720
    up=site/np.linalg.norm(site)
    east=np.cross(np.array([0,0,1]),up)
    east/=np.linalg.norm(east)
    north=np.cross(up,east)
    timeline=np.arange(0,options.days*86400,60,dtype=float)
    kinds=['circular','ELFO']
    with cf.ThreadPoolExecutor(max_workers=options.jobs) as pool:
        sims=list(pool.map(run,[(k,row) for k in kinds for row in elements.itertuples()]))
    days=pd.DataFrame([record for sim in sims for record in sim[0]])
    days.to_csv(out/'elfo_daily.csv',index=False)
    print('Hours per satellite per day, averaged across all days and all eight satellites')
    print((days.groupby('case').mean(numeric_only=True).drop(columns=['day'])/60).to_string())
    np.savez_compressed(out/'bits.npz',sky=np.stack([s[1] for s in sims]),south=np.stack([s[2] for s in sims]))
    for name,frame in days.groupby('case'):
        v=frame.groupby('day').visible_minutes.mean()/60
        print(name, 'daily range of 8-satellite average in hours', v.min(),v.max())
