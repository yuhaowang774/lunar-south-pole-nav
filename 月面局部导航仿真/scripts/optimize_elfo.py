"""Search 8-satellite constellations using GMAT trajectories, never time-shifted copies."""
import os, random, sys, json, itertools
from functools import lru_cache
import numpy as np
import pandas as pd
from numba import njit
from gmat_bank import PRIMARY,DENSE,BACKUP,WORK,OUT,key
from site_geometry import USER_POS, east,north,up,horizon_at,beacons3,beacon_rows

assert all(s['visible'] for s in beacons3)
B=np.array(beacon_rows(beacons3))
SEED=20261201
H_FLOOR=50.0
SEP=10.0
N=40321

def los(pos):
    u=pos-USER_POS
    u/=np.linalg.norm(u,axis=-1,keepdims=True)
    q=u @ np.array([east,north,up]).T
    az=np.degrees(np.arctan2(q[...,0],q[...,1]))%360
    ok=q[...,2]>np.sin(np.radians(horizon_at(az)))
    return np.concatenate([-q, np.ones((*ok.shape,1))],axis=-1)*ok[...,None]

def trajectories(e,layout):
    return np.stack([np.load(WORK/(key(e,r,m%45)+'.npy'),mmap_mode='r')[:,m//45] for r,m in layout],axis=1)

def catalog(e,folder):
    rows=[]; states={}
    for params in (PRIMARY+DENSE if e==0.8 else BACKUP):
        _,r,off=params
        x=np.load(WORK/(key(*params)+'.npy'),mmap_mode='r')
        h=np.linalg.norm(x,axis=-1)-1737.4
        for i in range(8):
            m=off+i*45
            bad=np.flatnonzero(h[:,i]<=0)
            rows.append([r,m,h[:,i].min(),h[:,i].argmin()/1440,bad[0]/1440 if bad.size else None])
            if h[:,i].min()>=H_FLOOR:
                states[(r,m)]=los(x[:,i]).astype(np.float32)
    df=pd.DataFrame(rows,columns=['RAAN','M','min_h_km','min_day','first_below_radius_day'])
    df.to_csv(folder/'altitudes.csv',index=False)
    keys=sorted(states)
    return keys,np.array([states[k] for k in keys]),df

@njit(cache=True)
def dops(H,idx,C):
    # Invert H^T H via the 3x3 Schur complement of the clock term.
    ntime=H.shape[1]
    out=np.empty((4,ntime))
    for t in range(ntime):
        a,b,c=C[0,0],C[0,1],C[0,2]
        d,f,g=C[1,1],C[1,2],C[2,2]
        x,y,z,n=C[0,3],C[1,3],C[2,3],C[3,3]
        for j in idx:
            u,v,w,l=H[j,t,0],H[j,t,1],H[j,t,2],H[j,t,3]
            a+=u*u; b+=u*v; c+=u*w; d+=v*v; f+=v*w; g+=w*w
            x+=u; y+=v; z+=w; n+=l
        out[0,t]=n-C[3,3]
        if n<4:
            out[1:,t]=1.e6
            continue
        x/=n; y/=n; z/=n
        a-=n*x*x; b-=n*x*y; c-=n*x*z
        d-=n*y*y; f-=n*y*z; g-=n*z*z
        aa=d*g-f*f; bb=c*f-b*g; cc=b*f-c*d
        dd=a*g-c*c; ff=b*c-a*f; gg=a*d-b*b
        det=a*aa+b*bb+c*cc
        if det<1.e-11 or gg<=0 or aa<=0 or dd<=0:
            out[1:,t]=1.e6
            continue
        p=(aa+dd+gg)/det
        clk=1/n+(x*x*aa+y*y*dd+z*z*gg+2*(x*y*bb+x*z*cc+y*z*ff))/det
        out[1,t]=np.sqrt(gg/det)
        out[2,t]=np.sqrt(p)
        out[3,t]=np.sqrt(p+clk)
    return out

C3=B.T@B
C0=np.zeros((4,4))
def metrics(H,idx,full=False):
    ids=np.array(idx,dtype=np.int64)
    vis,v,p,g=dops(H,ids,C3)
    v95,g95=np.percentile([v,g],95,axis=1)
    score=(v95+g95)*.5
    if not full:
        return score+max(0,5-vis.min())*.15+.1*np.mean(vis<6)
    _,v0,p0,g0=dops(H,ids,C0)
    return dict(score=score,minSat=int(vis.min()),meanSat=vis.mean(),V50=np.median(v),
        V95=v95,P50=np.median(p),G50=np.median(g),G95=g95,Gmax=g.max(),
        satOnlyP10=100*np.mean(p0<=10),satOnlyG95=np.percentile(g0,95),satOnlyV95=np.percentile(v0,95),
        satOnlyAvail=100*np.mean(g0<1e6))

@njit(cache=True)
def approach(x,y):
    # Closest point on the relative path segment between consecutive samples.
    best=1e20
    for t in range(len(x)-1):
        a=x[t,0]-y[t,0]; b=x[t,1]-y[t,1]; c=x[t,2]-y[t,2]
        u=x[t+1,0]-y[t+1,0]-a
        v=x[t+1,1]-y[t+1,1]-b
        w=x[t+1,2]-y[t+1,2]-c
        f=min(1.,max(0.,-(a*u+b*v+c*w)/(u*u+v*v+w*w+1e-20)))
        best=min(best,(a+u*f)**2+(b+v*f)**2+(c+w*f)**2)
    return np.sqrt(best)

@lru_cache(maxsize=2048)
def sep(e,a,b):
    x=trajectories(e,[a,b])
    return approach(x[:,0],x[:,1])

def search(e,robust=False):
    folder=OUT/(f'e{round(e*1000)}'+('_screened' if robust else ''))
    folder.mkdir(exist_ok=True)
    keys,H,df=catalog(e,folder)
    if robust:
        probe=pd.read_csv(OUT/'probes.csv')
        safe=probe[probe.ecc==e].groupby('RAAN').minHeight.min()
        use=[j for j,(r,m) in enumerate(keys) if safe.get(r,0)>=65]
        keys=[keys[j] for j in use]
        H=H[use]
        print('Screened RAANs',sorted({r for r,m in keys}),flush=True)
    print(e,'eligible',len(keys),flush=True)
    hmin=df.set_index(['RAAN','M']).min_h_km.to_dict()
    lookup={p:i for i,p in enumerate(keys)}
    planes=sorted({r for r,m in keys})
    pool={r:[m for a,m in keys if a==r] for r in planes}
    rng=random.Random(SEED)
    ts=np.random.default_rng(SEED).choice(N,960,replace=False)
    sample=np.ascontiguousarray(H[:,np.sort(ts)],dtype=np.float64)
    results=[]; counts={}
    for k in range(2 if robust else 1,min(5 if robust else 8,len(planes))+1):
        tested={}
        def add(layout):
            candidate=tuple(sorted(layout))
            if len(set(candidate))!=8 or len(set(r for r,m in candidate))!=k:return
            if any(p not in lookup for p in candidate):return
            ids=tuple(lookup[p] for p in candidate)
            if ids not in tested:tested[ids]=metrics(sample,ids)

        # Seed regular and irregular planes, balanced and unbalanced occupancy.
        for j in range(1350):
            rs=rng.sample(planes,k)
            if j%4==0:
                off=rng.choice(planes)
                rs=[min(planes,key=lambda r:abs((r-off-i*360/k+180)%360-180)) for i in range(k)]
            rr=rs+([rng.choice(rs) for _ in range(8-k)] if j%5==1 else (rs*8)[:8-k])
            phase=rng.randrange(24)*15
            ms=[(phase+45*i)%360 for i in range(8)]
            if j%3: rng.shuffle(ms)
            add(list(zip(rr,ms)))
            if j%2==0:
                add([(r,rng.choice(pool[r])) for r in rr])
        if not tested:continue
        for generation in range(28):
            elite=sorted(tested,key=tested.get)[:48]
            for j in range(280):
                c=[keys[i] for i in rng.choice(elite)]
                for _ in range(rng.choice([1,1,1,2,3])):
                    i=rng.randrange(8); r,m=c[i]; j2=rng.randrange(8)
                    q,p=c[j2]
                    change=rng.randrange(7)
                    if change==0:
                        s=rng.choice(planes)
                        c=[(s if a==r else a,b) for a,b in c]
                    elif change==1:c[i],c[j2]=(r,p),(q,m)
                    elif change==2:c[i]=(q,m)
                    elif change==3:
                        shift=rng.choice([-30,-15,15,30])
                        c=[(a,(b+shift)%360 if a==r else b) for a,b in c]
                    elif change==4:c[i]=(r,rng.choice(pool[r]))
                    elif change==5:c[i]=(r,(m+rng.choice([-15,15]))%360)
                    else:
                        shift=rng.randrange(24)*15
                        c=[(a,(b+shift)%360) for a,b in c]
                add(c)
        counts[k]=len(tested)
        # Full 1-minute re-ranking. Include phase-regular seeds even if the elite converges.
        ranked=sorted(tested,key=tested.get)
        finalists=ranked[:100]+ranked[100:600:10]
        for ids in finalists:
            params=[keys[i] for i in ids]
            z=metrics(H,ids,True)
            results.append(dict(planes=k,layout=json.dumps(params),minAlt=min(hmin[p] for p in params),**z))
        print('planes',k,'searched',len(tested),'best',min(x['score'] for x in results if x['planes']==k),flush=True)
    pd.Series(counts,name='unique_layouts').rename_axis('planes').to_csv(folder/'counts.csv')
    rank=pd.DataFrame(results).sort_values(['score','planes'])
    rank['sep_km']=np.nan
    for k,sub in rank.groupby('planes'):
        valid=0
        for ix,row in sub.iterrows():
            if row.minSat<5 or row.satOnlyAvail<100:continue
            pairs=list(map(tuple,json.loads(row.layout)))
            distance=min(sep(e,a,b) for a,b in itertools.combinations(pairs,2))
            rank.at[ix,'sep_km']=distance
            valid+=distance>=SEP
            if valid>=8:break
    rank.to_csv(folder/'finalists.csv',index=False)
    winners=rank[rank.sep_km>=SEP].drop_duplicates('planes')
    winners.to_csv(folder/'by_plane.csv',index=False)
    print(winners.round(4).to_string(index=False),flush=True)

if __name__=='__main__':
    for e in map(float,sys.argv[1:] or ['0.8','0.772']):search(e)
