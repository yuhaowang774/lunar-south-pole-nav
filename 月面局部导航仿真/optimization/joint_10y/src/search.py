from catalogue import *
import random
@njit(cache=True)
def quick(layouts,h,geom,dist,pen,planes):
 # Stage 1, deterministic random dates over the ten years.
 n=len(layouts);out=np.empty((n,9))
 for j in range(n):
  ids=layouts[j]
  sep=1e10;noise=0.;count=0
  for a in range(8):
   i=ids[a];noise+=pen[i]/8.
   found=False
   for b in range(a):
    k=ids[b];sep=min(sep,dist[i,k])
    if planes[k]==planes[i]:found=True
   count+=int(not found)
  if sep<10:
   out[j]=np.array([1e4+(10.-sep),0.,0.,0.,0.,0.,noise,sep,count])
   continue
  v=0.;g=0.;under5=0;under4=0;under3=0; Vp=0.;Gp=0.
  vals=dops(h,ids,geom)
  for z in range(h.shape[1]):
   s=vals[0,z];under5+=int(s<5);under4+=int(s<4);under3+=int(s<3)
   v+=vals[1,z];g+=vals[3,z]
   Vp+=min(6.,vals[1,z])**4;Gp+=min(7.,vals[3,z])**4
  f=1./h.shape[1]
  # robust high-order moment replaces the quantile during first pass
  vv=(Vp*f)**.25;gg=(Gp*f)**.25
  cost=.5*(vv+gg)+f*(3.*under5+10.*under4+45.*under3)+noise+.015*max(0.,20.-sep)
  out[j]=np.array([cost,under5*f,under4*f,under3*f,v*f,g*f,noise,sep,count])
 return out
@njit(cache=True)
def coverage(m,ids):
 n0=0;n1=0;n2=0;low=8;gap=0;longest=0
 for j in range(m.shape[1]):
  t=0
  for i in ids:t+=m[i,j]
  n0+=int(t<5);n1+=int(t<4);n2+=int(t<3);low=min(t,low)
  if t<4:
   gap+=1;longest=max(gap,longest)
  else:gap=0
 return n0/m.shape[1],n1/m.shape[1],n2/m.shape[1],low,longest*5
def setup():
 cat=pd.read_csv('catalogue.csv')
 active=cat[(cat.days>3652.9999)&(cat.hmin>=100)]
 ids=list(active.id)
 tags=list(cat.label);n=len(cat)
 pl=cat.plane.to_numpy()
 pen=(.5*cat.delta_e+.002*cat.delta_w+.0007*np.maximum(0.,180.-cat.hmin)).to_numpy()
 rr={s:j for j,s in enumerate(tags)}
 dist=np.zeros((n,n))
 for a,b,d in pd.read_csv('links.csv')[['a','b','dist_km']].values:
  dist[rr[a],rr[b]]=dist[rr[b],rr[a]]=d
 H=np.zeros((n,len(sample),4),'f4')
 for i in ids:H[i]=np.load(tags[i]+'.H.npy')
 return cat,ids,tags,pl,pen,dist,H
def solve(target='solution',ngen=18,pop=780):
 cat,ids,tags,pl,pen,dist,H=setup()
 r=random.Random(seed)
 n=len(cat)
 out=Path(target);out.mkdir(exist_ok=True)
 sets={u:list(j for j in ids if pl[j]==u) for u in sorted(set(pl[ids]))}
 print('eligible',len(ids),'planes',len(sets),'sets',list(map(len,sets.values())),flush=True)
 def choose(k):
  groups=r.sample(list(sets),k)
  pool=[r.choice(sets[j]) for j in groups]
  remains=[i for j in groups for i in sets[j] if i not in pool]
  if len(remains)<8-k:return None
  return tuple(sorted(pool+r.sample(remains,8-k)))
 def mutate(u,k):
  p=list(u)
  if r.random()<.48:
   a=r.choice(p);g=pl[a];anc=[i for i in p if pl[i]==g]
   opts=[j for j,q in sets.items() if len(q)>=len(anc) and (j==g or not any(pl[m]==j for m in p))]
   if opts:
    return tuple(sorted([i for i in p if pl[i]!=g]+r.sample(sets[r.choice(opts)],len(anc))))
  for _ in range(r.choice([1,1,2,3])):
   a=r.choice(p);p.remove(a)
   used=set(pl[p])
   opts=[i for i in ids if i not in p and len(used|{pl[i]})==k and all(dist[i,j]>=10 for j in p)]
   if not opts:return None
   p.append(r.choice(opts))
  return tuple(sorted(p))
 def proposals(k,elite,seen,limit):
  batch=set()
  attempts=0
  while len(batch)<limit and attempts<limit*9:
   attempts+=1
   u=choose(k) if not elite or r.random()<.23 else mutate(r.choice(elite),k)
   if u and u not in seen:batch.add(u)
  return sorted(batch)
 records=[];n0=0;near=[]
 short=H[:,:2048].copy()
 quick(np.array([ids[:8]],np.int64),short,C3,dist,pen,pl)
 for k in range(1,min(9,len(sets)+1)):
  if sum(sorted([len(v) for v in sets.values()],reverse=True)[:k])<8:continue
  seen=set();rank={};elite=[];mx=0.
  best=[];extra=[]
  for gen_i in range(ngen):
   if k<=2:
    if gen_i:break
    batch=[]
    for group in itertools.combinations(sets,k):
     candidates=sorted(i for g in group for i in sets[g])
     batch.extend(u for u in itertools.combinations(candidates,8) if len(set(pl[list(u)]))==k)
   else:batch=proposals(k,elite,seen,pop if gen_i else pop*3)
   if not batch:break
   vals=quick(np.array(batch,np.int64),short,C3,dist,pen,pl)
   for u,row in zip(batch,vals):
    seen.add(u)
    if row[7]>mx:mx=row[7]
    if row[0]<1.e4:
     rank[u]=row
   best=sorted(rank,key=lambda u:rank[u][0])
   elite=list(best[:max(18,pop//14)])
   if len(best)>0:
    extra=sorted(rank,key=lambda u:rank[u][1]+4*rank[u][2]+12*rank[u][3])
    elite+=extra[:18]
   if not elite and k<3 and gen_i>2:break
  print(k,len(seen),len(rank),'maxsep',round(mx,2),'best',best[:1],flush=True)
  records.append([k,len(seen),len(rank),mx])
  near+=list(dict.fromkeys(best[:100]+(extra[:25] if elite else [])))
 save(pd.DataFrame(records,columns=['planes','sampled','spacing_pass','max_screened_sep_km']),str(out/'counts'))
 V=np.zeros((n,(N-1)//5+1),dtype='u1')
 for i in ids:V[i]=np.load(tags[i]+'.visible.npy')
 records=[]
 for u in near:
  ix=np.array(u,dtype=np.int64)
  f5,f4,f3,low,gap=coverage(V,ix)
  vcount,v,p,g=dops(H,ix,C3)
  v50,v95=np.percentile(v,[50,95]);g50,g95=np.percentile(g,[50,95])
  sep=min(dist[i,j] for i,j in itertools.combinations(u,2))
  noise=np.mean(pen[ix])
  score=.5*(v95+g95)+3*f5+10*f4+45*f3+noise+.015*max(0,20-sep)+.1*max(0,3-low)+.4*max(0,2-low)
  records.append(dict(ids='-'.join(map(str,u)),planes=len(set(pl[ix])),J=score,ge5=100*(1-f5),ge4=100*(1-f4),ge3=100*(1-f3),minSat=low,under4_min=gap,V50=v50,V95=v95,G50=g50,G95=g95,sep_est=sep,drift_and_height_penalty=noise))
 if records:
  results=pd.DataFrame(records).sort_values('J',kind='stable')
  save(results,str(out/'ranking'))
  top=results.drop_duplicates('planes')
  save(top,str(out/'best'))
  print(top.round(4).to_string(index=False),flush=True)
if __name__=='__main__':solve(*([sys.argv[1]]+[int(t) for t in sys.argv[2:]] if len(sys.argv)>1 else []))
