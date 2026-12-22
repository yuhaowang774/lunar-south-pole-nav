from search import *
@njit(cache=True)
def pop(x):
 x=x-((x>>np.uint64(1))&np.uint64(0x5555555555555555))
 x=(x&np.uint64(0x3333333333333333))+((x>>np.uint64(2))&np.uint64(0x3333333333333333))
 x=(x+(x>>np.uint64(4)))&np.uint64(0x0F0F0F0F0F0F0F0F)
 return (x*np.uint64(0x0101010101010101))>>np.uint64(56)
@njit(cache=True)
def outages(bits,ids):
 n4=0;n5=0
 i,j,k,l,m,n,o,p=ids
 for z in range(bits.shape[1]):
  a,b,c,d,e,f,g,h=bits[i,z],bits[j,z],bits[k,z],bits[l,z],bits[m,z],bits[n,z],bits[o,z],bits[p,z]
  x=a^b^c;y=(a&b)|((a^b)&c);u=d^e^f;v=(d&e)|((d^e)&f)
  w=x^u^g;r=(x&u)|((x^u)&g)
  two=y^v^r;four=(y&v)|((y^v)&r)
  n5+=pop(four|(two&w&h))
  n4+=pop(four&(two|w|h))
 return n5,n4
def local(target):
 folder=Path(target)
 cat,ids,tags,pl,pen,dist,H=setup()
 table=pd.read_csv(folder/'ranking.csv')
 top=table.sort_values('J')
 starts=pd.concat([top.head(35),top.drop_duplicates('planes'),top.nlargest(24,'ge5'),top.nlargest(12,'ge4'),top[top.sep_est>=28].head(10)]).drop_duplicates('ids')
 starters=[tuple(map(int,s.split('-'))) for s in starts.ids]
 if target=='solution':
  for src in ['scout','prelim']:
   path=Path(src)/'ranking.csv'
   if path.exists():
    q=pd.read_csv(path)
    priors=pd.concat([q[q.minSat>=4].head(15),q.nlargest(10,'ge5')])
    starters.extend(tuple(map(int,s.split('-'))) for s in priors.ids)
  starters=list(dict.fromkeys(starters))
 K=(N-1)//5+1
 masked=np.zeros((len(tags),(K+63)//64),'u8')
 for i in ids:
  bits=np.load(tags[i]+'.visible.npy')
  masked[i]=np.packbits(np.pad(1-bits,(0,(-K)%64))).view('u8')
 for u in starters[:5]:
  count=outages(masked,np.array(u,dtype='i8'))
  tr=np.sum([np.load(tags[i]+'.visible.npy') for i in u],axis=0)
  assert count==(np.count_nonzero(tr<5),np.count_nonzero(tr<4)),(count,(np.count_nonzero(tr<5),np.count_nonzero(tr<4)))
 fast=H[:,:2048].copy()
 compatible={i:set(j for j in ids if dist[i,j]>=10) for i in ids}
 alt={};chosen=set(starters)
 for iteration in range(6):
  batch=set()
  for u in starters:
   for old in u:
    seven=set(u)-{old}
    opts=set.intersection(*(compatible[k] for k in seven))
    for extra in opts:batch.add(tuple(sorted(seven|{extra})))
  batch=sorted(batch-set(alt))
  if not batch:break
  idx=np.array(batch,dtype='i8')
  vals=quick(idx,fast,C3,dist,pen,pl)
  for u,f,i in zip(batch,vals,idx):
   n5,n4=outages(masked,i)
   alt[u]=(f[0]-3*f[1]-10*f[2]-45*f[3]+3*n5/K+10*n4/K,n5,n4)
  feasible=[u for u in alt if alt[u][2]==0]
  first=sorted(feasible,key=lambda u:alt[u][0])[:36]
  first+=sorted([u for u in feasible if min(dist[i,j] for i,j in itertools.combinations(u,2))>=20],key=lambda u:alt[u][0])[:12]
  best5=sorted(alt,key=lambda u:alt[u][1]+alt[u][2]*5)[:24]
  best4=sorted(alt,key=lambda u:(alt[u][2],alt[u][0]))[:24]
  econ=sorted(alt,key=lambda u:alt[u][0])[:18]
  starters=list(dict.fromkeys(first+best4+best5+econ))
  chosen.update(starters)
  print('pass',iteration,'unique',len(alt),'zero gaps',len(feasible),'min outages',alt[best5[0]][1],alt[best4[0]][2],flush=True)
 for u in sorted(alt,key=lambda u:(alt[u][2]>0,alt[u][0]))[:90]:chosen.add(u)
 V=np.zeros((len(tags),K),'u1')
 for i in ids:V[i]=np.load(tags[i]+'.visible.npy')
 def precise(u):
  ix=np.array(u,dtype=np.int64)
  f5,f4,f3,low,gap=coverage(V,ix)
  vcount,v,p,g=dops(H,ix,C3)
  v50,v95=np.percentile(v,[50,95]);g50,g95=np.percentile(g,[50,95])
  sep=min(dist[i,j] for i,j in itertools.combinations(u,2))
  noise=np.mean(pen[ix])
  score=.5*(v95+g95)+3*f5+10*f4+45*f3+noise+.015*max(0,20-sep)+.1*max(0,3-low)+.4*max(0,2-low)
  return dict(ids='-'.join(map(str,u)),planes=len(set(pl[ix])),J=score,ge5=100*(1-f5),ge4=100*(1-f4),ge3=100*(1-f3),minSat=low,under4_min=gap,V50=v50,V95=v95,G50=g50,G95=g95,sep_est=sep,drift_and_height_penalty=noise)
 extra=pd.DataFrame([precise(u) for u in sorted(chosen)])
 save(table,str(folder/'first_stage'))
 out=pd.concat([table,extra]).drop_duplicates('ids').sort_values('J',kind='stable')
 save(out,str(folder/'ranking'))
 save(out.drop_duplicates('planes'),str(folder/'best'))
 save(pd.DataFrame([dict(ids='-'.join(map(str,u)),q=val[0],under5=val[1],under4=val[2]) for u,val in alt.items()]),str(folder/'exchanges'))
 print(out[out.minSat>=4].head(4).round(5).to_string(index=False),flush=True)
 print(out.nlargest(2,'ge5').round(5).to_string(index=False),flush=True)
if __name__=='__main__':local(sys.argv[1])
