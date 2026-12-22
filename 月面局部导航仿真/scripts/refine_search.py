from validate_elfo import *
from optimize_elfo import SEED
import random
from concurrent.futures import ThreadPoolExecutor
def refine(states,folder):
    H=np.stack([los(x) for x in states.values()])
    keys=list(states)
    sample=H[:,::19].copy()
    rng=random.Random(SEED)
    rows=[]
    for k in [2,3]:
        rank={}
        def add(ids):
            ids=tuple(sorted(ids))
            if len(set(ids))!=8 or len({keys[i][0] for i in ids})!=k or ids in rank:return
            z=dops(sample,np.array(ids),C3)
            if z[0].min()<5:return
            rank[ids]=max(np.percentile(t,95,axis=1).mean() for t in np.array_split(z[[1,3]],2,axis=1))
        for row in pd.read_csv(OUT/'e772_screened'/'finalists.csv').itertuples():
            if row.planes==k and all(tuple(p) in states for p in json.loads(row.layout)):
                add([keys.index(tuple(p)) for p in json.loads(row.layout)])
        for i in range(2500):
            ms=list(range(0,360,45))
            rng.shuffle(ms)
            rs=[0,210]*4
            if k==3:rs[-1]=330
            add([keys.index((r,(m+rng.choice([0,0,-15,15]))%360)) for r,m in zip(rs,ms)])
        for j in range(20):
            elite=sorted(rank,key=rank.get)[:40]
            for _ in range(450):
                ids=list(rng.choice(elite))
                i=rng.randrange(8)
                r,m=keys[ids[i]]
                if rng.random()<.5:r=rng.choice([0,210,330][:k])
                m=(m+rng.choice([0,15,-15,30,-30,45,-45]))%360
                ids[i]=keys.index((r,m))
                add(ids)
        print('phase check',k,len(rank),flush=True)
        tested=[]
        for ids in sorted(rank,key=rank.get)[:130]:
            a=metrics(H[:,:N],ids,True)
            b=metrics(H[:,N-1:],ids,True)
            if min(a['minSat'],b['minSat'])<5 or min(a['satOnlyAvail'],b['satOnlyAvail'])<100:continue
            tested.append((max(a['score'],b['score']),ids))
        for score,ids in sorted(tested):
            pairs=sorted(keys[i] for i in ids)
            if min(approach(states[a],states[b]) for a,b in itertools.combinations(pairs,2))<SEP:continue
            rows.append(dict(planes=k,layout=json.dumps(pairs),score56=score,screened=len(rank)))
            break
    pd.DataFrame(rows).to_csv(folder/'by_plane.csv',index=False)
    print(rows,flush=True)
    def rerun(row):
        params=json.loads(row['layout'])
        x=reference('cert772_'+str(row['planes'])+'_refined',params,.772)
        first=validate(x[:N]);last=validate(x[N-1:])
        err=np.linalg.norm(x[:N]-trajectories(.772,params),axis=2).max()
        return dict(**row,**first,maxDiff_km=err,**{'test_'+k:v for k,v in last.items()})
    with ThreadPoolExecutor(2) as pool:
        pd.DataFrame(list(pool.map(rerun,rows))).to_csv(folder/'validation.csv',index=False)
