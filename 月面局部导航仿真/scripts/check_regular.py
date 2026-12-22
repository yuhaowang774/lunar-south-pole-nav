"""Evaluate every available two-plane equally spaced quartet pair on the bank."""
import itertools,json,sys
import numpy as np
import pandas as pd
from optimize_elfo import catalog,OUT,metrics,sep,SEP,N

def regular(e):
    folder=OUT/f'e{round(1000*e)}'
    keys,H,df=catalog(e,folder)
    lookup={p:i for i,p in enumerate(keys)}
    sets=[]
    for r in sorted({r for r,m in keys}):
        for m in range(0,90,15):
            c=[(r,m+i*90) for i in range(4)]
            if all(a in lookup for a in c):sets.append(c)
    ranks=[]
    sample=H[:,::10].copy()
    for a,b in itertools.combinations(sets,2):
        if a[0][0]==b[0][0]:continue
        pairs=a+b
        ids=[lookup[k] for k in pairs]
        z=metrics(sample,ids,True)
        if z['minSat']>=5 and z['satOnlyAvail']==100:
            ranks.append((z['score'],pairs))
    rows=[]
    for _,pairs in sorted(ranks)[:40]:
        ids=[lookup[k] for k in pairs]
        z=metrics(H,ids,True)
        if z['minSat']<5 or z['satOnlyAvail']<100:continue
        distance=min(sep(e,a,b) for a,b in itertools.combinations(pairs,2))
        rows.append(dict(layout=json.dumps(pairs),sep_km=distance,**z))
    df=pd.DataFrame(rows).sort_values('score')
    df.to_csv(folder/'regular.csv',index=False)
    pick=df[df.sep_km>=SEP].iloc[0]
    print('regular',e,len(ranks),pick.layout,pick.score,flush=True)
    from validate_elfo import reference,validate
    x=reference(f'regular{round(1000*e)}',json.loads(pick.layout),e)
    test=[dict(startDay=d,layout=pick.layout,**validate(x[d*1440:d*1440+N])) for d in [0,28]]
    pd.DataFrame(test).to_csv(folder/'regular_check.csv',index=False)
    print(test,flush=True)

if __name__=='__main__':
    for arg in sys.argv[1:]:regular(float(arg))
