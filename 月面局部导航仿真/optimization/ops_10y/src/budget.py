from config import *
from optimize import policy,parameters
def fuel(dv,isp=220.,mass=250.):
 # Dry mass (kg), impulses integrated as magnitudes (m/s), effective Isp in seconds.
 return mass*np.expm1(dv/(9.80665*isp))
def summarize():
 cases=pd.read_csv('cases.csv').case.to_list()+['hybrid1','hybrid2','hybrid3','hybrid50','stress','fallback']
 burns=pd.concat([pd.read_csv(c+'/burns.csv') for c in cases],ignore_index=True)
 metrics=pd.concat([pd.read_csv(c+'/metrics.csv') for c in cases],ignore_index=True)
 local=pd.concat([pd.read_csv(c+'/events.csv') for c in cases],ignore_index=True)
 save(local,'events_checked.csv')
 save(metrics,'navigation.csv')
 save(burns.drop(columns=['check_mms']),'maneuvers.csv')
 f=burns[burns['mode']>0]
 s=[]
 for (case,sat),x in f.groupby(['case','sat']):
  dv=x.dv_mps.sum()
  v=x[x['mode']>=3].dv_mps
  assert len(v)
  s.append(dict(case=case,sat=sat,inject=x[x['mode']<=2].dv_mps.sum(),phase=x[x['mode']==3].dv_mps.sum(),avoid_window=x[x['mode']==4].dv_mps.sum(),n=len(x),n_guard=sum(x['mode']==4),total=dv,kg220=fuel(dv),min_mms=v.min()*1.e3,max_mms=v.max()*1.e3,min_impulse_Ns=v.min()*250,n_lt_01_mms=(v<.0001).sum()))
 z=pd.DataFrame(s);save(z,'sat_costs.csv')
 record=[]
 for c in cases:
  q=z[z.case==c];p=metrics[(metrics.case==c)&(metrics.kind=='total')&(metrics.year==10)].iloc[0]
  assert np.isclose(q.total.max(),p.dv_max) and np.isclose(q.total.mean(),p.dv_mean)
  assert q.n.sum()==p.burns
  h=burns[(burns.case==c)&(burns['mode']>=0)&(burns.day>=1)]
  intervals=np.concatenate([np.diff(a.day.values) for _,a in h.groupby('sat')])
  record.append(dict(**p.to_dict(),sum_insertion=q.inject.sum(),sum_phase=q.phase.sum(),sum_window=q.avoid_window.sum(),sum_dv=q.total.sum(),sum_kg220=q.kg220.sum(),max_kg220=q.kg220.max(),min_impulse_Ns=q.min_impulse_Ns.min(),decision_days=np.median(intervals),opportunities=len(h)))
 report=pd.DataFrame(record)
 save(report,'comparison.csv')
 init=pd.read_csv('initial_gmat.csv')
 # A stress envelope combines the largest of the 24 injection efforts on each satellite
 # with the largest actual post-insertion expenditure in the listed years-long scenarios.
 per=[];bud=[]
 for scheme,subset in [('hybrid',['hybrid1','hybrid2','hybrid3','hybrid50','stress','fallback']),('guard',['guard1','guard2','guard3','higher','tighter']),('economy',['economy','econ2','econ3','econ50'])]:
  cost=z[z.case.isin(subset)]
  for k in range(1,9):
   q=cost[cost.sat==k]
   peak=init[init.sat==k].total.max()
   v=(q.phase+q.avoid_window).max()
   total=peak+v
   per.append(dict(scheme=scheme,sat=k,max_insert=peak,max_post=v,envelope=total,with30=total*1.3,kg220_30=fuel(total*1.3),max_case=q.total.max(),max_actions=q.n.max()))
  v=np.array([x['envelope'] for x in per if x['scheme']==scheme])
  for isp,margin in itertools.product([150,220,300],[0,0.3,0.5]):
   dv=v*(1+margin)
   equip=np.ceil(dv.max()*10)/10.
   bud.append(dict(scheme=scheme,isp=isp,margin=margin,worst_sat=dv.argmax()+1,max_mps=dv.max(),max_kg=fuel(dv.max(),isp),sum_kg=fuel(dv,isp).sum(),common_mps=equip,common_kg=fuel(equip,isp),common_fleet_kg=8*fuel(equip,isp)))
 save(per,'envelope.csv');save(bud,'propellant.csv')
 events=pd.read_csv('encounters.csv').sort_values('distance')
 out=[]
 for a in events[events.distance<20].itertuples():
  entry=dict(sat1=a.i,sat2=a.j,day=a.t/D,ref_km=a.distance)
  for c in cases:
   cl=pd.read_csv(c+'/close.csv')
   sl=cl[(cl.i==a.i)&(cl.j==a.j)&(abs(cl.t-a.t)<3600)]
   entry[c]=sl.distance.min() if len(sl) else np.nan
  out.append(entry)
 save(out,'avoidance.csv')
 plans,details=policy('cheap',28,20,2)
 save(details,'schedule.csv')
 a0=parameters('cheap')
 save([dict(sat=i,first_h=a,second_h=a+b) for i,(a,b) in a0.items()],'chosen_insertion.csv')
 print(report[['case','sep_km','sat_min','ge5','dv_max','dv_mean','burns','sum_kg220','lead_max']].round(5).to_string(index=False))
 print(pd.DataFrame(bud).query('isp==220 and margin==0.3').to_string(index=False))
 print(pd.DataFrame(out).to_string(index=False))
if __name__=='__main__':summarize()
