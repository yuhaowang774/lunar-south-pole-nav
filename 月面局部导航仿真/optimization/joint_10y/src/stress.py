"""Recombine the 3 long error histories per spacecraft. These combinations share trajectories."""
from improve import outages
from catalogue import *

def paired_stress():
 tags=[f'error/d{draw:02d}/s{s}' for s in range(1,9) for draw in range(1,4)]
 a=[load(t) for t in tags]
 if min(x[-1,0] for x in a)<(N-1)*60-.01:
  raise RuntimeError('At least one trajectory ended early, no complete resampling possible')
 pairs=[(i,j) for i,j in itertools.combinations(range(24),2) if i//3!=j//3]
 worst={p:(np.inf,-1) for p in pairs}
 mask=np.zeros((24,(N+63)//64*64),dtype=np.uint8)
 for d in range(0,3653,32):
  lo=d*1440
  hi=min(d+32,3653)*1440+1
  tm=np.arange(lo,hi)*60.
  b=np.stack([spline(v,tm,slice(7,10)) for v in a])
  for i in range(24):mask[i,lo:hi]=1.-los(b[i])[:,3]
  for i,j in pairs:
   closest,sec=pair_min(b[i],b[j])
   if closest<worst[i,j][0]+1:
    closest,sec=refine(a[i],a[j],sec+tm[0],tm[0],tm[-1])
    worst[i,j]=min(worst[i,j],(closest,sec))
  if d%320==0:print('stress day',d,flush=True)
 bits=np.packbits(mask,axis=1).view('u8')
 rows=[]
 for (i,j),(r,t) in worst.items():
  rows.append([i//3+1,i%3+1,j//3+1,j%3+1,r,t/86400])
 save(pd.DataFrame(rows,columns=['sat_a','draw_a','sat_b','draw_b','sep_km','day']),'stress_pairs')
 out=[]
 h=[attributes(t)['hmin'] for t in tags]
 for trial in itertools.product(range(3),repeat=8):
  ix=np.array([3*k+d for k,d in enumerate(trial)],dtype='i8')
  n5,n4=outages(bits,ix)
  r,t,i,j=min((*worst[i,j],i,j) for i,j in itertools.combinations(ix,2))
  alt=min(h[i] for i in ix)
  if len(set(trial))==1:
   table=pd.read_csv('error/d%02d/performance.csv'%(trial[0]+1)).iloc[-1]
   assert abs(table.sep-r)<.002 and abs(table.ge5-(1-n5/N)*100)<.00001
   vis=np.load('error/d%02d/minutes.npz'%(trial[0]+1))['vs']
   assert n4==(vis<4).sum() and n5==(vis<5).sum()
  out.append([''.join(str(1+x) for x in trial),alt,r,f'S{i//3+1}-S{j//3+1}',t/86400,n4,n5,100*(1-n4/N),100*(1-n5/N)])
 q=pd.DataFrame(out,columns=['draws_S1_to_S8','hmin_km','sep_km','pair','day','under4','under5','ge4','ge5'])
 save(q,'stress')
 print(q.describe(),flush=True)
 print('pass spacing',sum(q.sep_km>=10),'no outages',sum(q.under4==0),flush=True)

if __name__=='__main__':paired_stress()

