from control import *
# The design grid is evaluated on a first-order phase and encounter model, then checked in GMAT.
from numba import njit
E=pd.read_csv('encounters.csv').sort_values('distance').reset_index(drop=True)
models=pd.read_csv('insert_rank.csv')
def insertion_set(key):
 if key=='balanced':return pplan
 if key=='cheap':cost=models['mean']+.1*models.p95
 if key=='delayed':cost=models.score+10*(models.start<3)
 if key=='tight':cost=models.score+.002*models.range95+.05*models.rate95
 return models.assign(cost=cost).sort_values('cost').drop_duplicates('sat').sort_values('sat')
def parameters(key):
 return {int(r.sat):(int(r.start),int(r.coast)) for r in insertion_set(key).itertuples()}
def timing(cycle,key):
 p=parameters(key);ts=[]
 for i in range(1,9):ts.append(schedule(i,cycle,sum(p[i])*3600,T))
 return ts
def options(ts,guard,extra=2):
 # Reserve the whole interval bracketing a nominal encounter. Share shift between both satellites.
 # If more than one event affects a slot, keep the more restrictive one, smallest nominal miss first.
 out=[];rec=[]
 for a in ts:out.append(np.zeros(len(a)))
 for v in E.itertuples():
  if v.distance>=guard:break
  h=v.along
  req=np.sign(h)*(np.sqrt(max(0.,(guard+extra)**2-v.lateral**2))-abs(h))/v.sensitivity
  # Max 9 seconds per satellite. Larger offsets require a different plan.
  req=np.clip(req,-18,18)
  for sat,sign in [(v.i,1),(v.j,-1)]:
   j=sat-1;k=np.searchsorted(ts[j][:,0],v.t)-1
   if k<1:continue
   for w in [k-1,k]:
    if out[j][w]==0:
     out[j][w]=sign*req*.5
     rec.append(dict(i=v.i,j=v.j,day=v.t/D,nominal=v.distance,guard=guard,goal=guard+extra,sat=sat,begin_day=ts[j][w,0]/D,target_s=out[j][w]))
 return out,rec
def policy(key,cycle,guard,extra):
 ts=timing(cycle,key)
 v,rec=options(ts,guard,extra)
 return [dict((int(t),float(u)) for t,u in zip(q[:,0],x) if u!=0) for q,x in zip(ts,v)],rec
@njit(cache=True)
def experiment(steps,rate_factor,sense,signal,noise,values,n,dt0,band):
 # phase lead in s, rate in s/day, correction in mm/s.
 ns,nt=signal.shape
 lead=np.zeros((ns,nt+1));dvs=np.empty(ns);count=np.zeros(ns);ca=np.zeros(ns)
 for j in range(ns):
  dv=values[j,0]
  x=values[j,1]+dt0*values[j,2];rate=values[j,2]
  for k in range(nt):
   lead[j,k]=x
   day=steps[k];u=rate_factor[k];ref=signal[j,k]
   dx=x+noise[j,k,0]
   q=rate+noise[j,k,1]
   pred=dx+q*day-ref
   alert=(ref!=0 or (k>0 and signal[j,k-1]!=0))
   if abs(pred)>band or alert:
    b=pred/(u*day)*(1.+noise[j,k,2])+noise[j,k,3]
    dv+=abs(b)*.001
    rate-=u*b
    count[j]+=1
    if alert:ca[j]+=1
   # Small residual drift of mean motion between updates, including secular force and tracking mismatch.
   rate+=noise[j,k,4]*np.sqrt(day/28)
   x+=rate*day
  lead[j,nt]=x
  dvs[j]=dv
 return lead,dvs,count,ca
def prepare(ts,key):
 out=[]
 for i,a in enumerate(ts,1):
  a0,b0=parameters(key)[i]
  p=choices[(choices.draw>=4)&(choices.sat==i)&(choices.start==a0)&(choices.coast==b0)].sort_values('draw')
  assert len(p)==21
  val=p[['dv','phase','rate']].to_numpy()
  t=np.r_[a[:,0],T];steps=np.diff(t)/D
  R=norm(a[:,1:4]);v=norm(a[:,4:])
  sma=1/(2/R-v*v/mu)
  K=3*sma/mu*D
  factor=K*v*1.e-6
  rng=np.random.default_rng(20261224+i)
  eta=rng.normal(size=(21,len(a),5))
  eta[:,:,0]*=.005/v
  eta[:,:,1]*=K*np.hypot(v*1.e-7,mu/R**2*.005)
  eta[:,:,2]*=.005
  eta[:,:,3]*=.05
  eta[:,:,4]*=.012
  out.append((steps,factor,v,eta,val,(t[0]/D-(a0+b0)/24),t))
 return out
def one_fit(pars,targets,band):
 fuel=[];count=[];ca=[];delays=[];exc=[]
 for k,((steps,factor,sense,eta,values,dt0,t),target) in enumerate(zip(pars,targets)):
  sg=np.tile(target,(21,1))
  lead,dvs,n,nb=experiment(steps,factor,sense,sg,eta,values,21,dt0,band)
  delays.append(np.array([np.interp(ET,t,y,left=0.) for y in lead]))
  exc.append(abs(lead).max(1))
  fuel.append(dvs);count.append(n);ca.append(nb)
 lt=np.transpose(np.array(delays),(0,2,1))
 diff=lt[EI,EX]-lt[EJ,EX]
 risk=np.hypot(EA[:,None]+EK[:,None]*diff,EL[:,None])
 sep=risk.min(0)
 dv=np.array(fuel);burns=np.array(count)
 return dict(dv_mean=dv.mean(),dv_max=dv.max(),dv95=np.percentile(dv,95),peak95=np.percentile(dv.max(0),95),n_burn=burns.mean()+2,n_ca=np.mean(np.sum(ca,axis=0)),sep_min=sep.min(),sep_p05=np.percentile(sep,5),fail=np.sum(sep<10),peak_phase=np.max(exc),phase95=np.percentile(np.max(exc,axis=0),95))
ET=E.t.to_numpy();EA=E.along.to_numpy();EK=E.sensitivity.to_numpy();EL=E.lateral.to_numpy()
EI=E.i.to_numpy()-1;EJ=E.j.to_numpy()-1;EX=np.arange(len(ET))
def search():
 rows=[]
 for key in ['cheap','balanced','delayed','tight']:
  for cycle in [7,14,21,28,42,56,84,112]:
   ts=timing(cycle,key);pars=prepare(ts,key)
   for guard,extra in [(0,0),(18,2),(20,2),(22,2),(25,3)]:
    tg,_=options(ts,guard,extra)
    for band in [0.,1.,2.,4.,6.]:
     q=one_fit(pars,tg,band)
     # Protective screening margins are engineering preferences, not probability bounds.
     viable=q['sep_min']>=14 and q['sep_p05']>=15 and q['phase95']<=12 and q['peak_phase']<=18
     score=q['dv_mean']+.3*q['peak95']+.00032*q['n_burn']+.0015*q['phase95']+.005*max(0.,18-q['sep_p05'])
     rows.append(dict(key=key,cycle=cycle,band=band,guard=guard,extra=extra,viable=viable,score=score,**q))
 r=pd.DataFrame(rows).sort_values(['viable','score'],ascending=[False,True])
 save(r,'grid.csv')
 print(r.head(10).round(4).to_string(index=False))
 print(r.drop_duplicates('cycle').round(4).to_string(index=False))
if __name__=='__main__':search()

