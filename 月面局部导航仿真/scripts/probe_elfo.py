"""Additional 56-day screening at multiple phases, to find robust alternatives."""
from validate_elfo import *
from concurrent.futures import ThreadPoolExecutor

def check(task):
    e,j,layout=task
    x=reference(f'probe{round(e*1000)}_{j}',layout,e)
    h=np.linalg.norm(x,axis=2)-1737.4
    return [dict(ecc=e,RAAN=r,M=m,minHeight=h[:,i].min(),day=h[:,i].argmin()/1440) for i,(r,m) in enumerate(layout)]

if __name__=='__main__':
    tasks=[]
    for e,rr in [(0.8,[210,220,225,240,250,255,270,280,285,300]),(.772,range(0,360,30))]:
        for j in range(0,len(rr),2):
            tasks.append((e,j,[(r,m) for r in rr[j:j+2] for m in (0,90,180,270)]))
    with ThreadPoolExecutor(2) as pool:
        rows=[]
        for batch in pool.map(check,tasks):
            rows.extend(batch)
            pd.DataFrame(rows).to_csv(OUT/'probes.csv',index=False)
            print(batch[0]['ecc'],batch[0]['RAAN'],np.round([z['minHeight'] for z in batch],1),flush=True)
