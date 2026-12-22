"""Refine phase choices on the leading RAANs using full 56-day GMAT tracks."""
from validate_elfo import *
from concurrent.futures import ThreadPoolExecutor
from optimize_elfo import SEED
import random
folder=OUT/'e772_refined'
folder.mkdir(exist_ok=True)
e=.772

def pool56(p):
    r,off=p
    params=[(r,m) for m in range(off,360,45)]
    x=reference(f'phase56_{r}_{off}',params,e)
    return list(zip(params,x.transpose(1,0,2).copy()))
if __name__=='__main__':
    with ThreadPoolExecutor(6) as pool:
        states=dict(t for group in pool.map(pool56,itertools.product([0,210,330],[0,15,30])) for t in group)
    print('bank ready',len(states),flush=True)
    from refine_search import refine
    refine(states,folder)
