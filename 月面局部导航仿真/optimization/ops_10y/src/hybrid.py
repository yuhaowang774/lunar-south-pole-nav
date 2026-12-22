from optimize import *
from compact import compact
def hybrid(inner=28):
 # Regular 56-revolution decisions, insert intermediate updates near the three tightest reference encounters.
 fixed=timing(56,'cheap');fast=timing(inner,'cheap')
 times=[]
 for i,a in enumerate(fast,1):
  mask=np.isin(a[:,0],fixed[i-1][:,0])
  for r in E.query('distance<20').itertuples():
   if i in [r.i,r.j]:
    k=np.searchsorted(a[:,0],r.t)-1
    mask[k-2:k+3]=True
  times.append(a[mask])
 return times
def fit():
 rows=[]
 for inner in [14,28]:
  t=hybrid(inner)
  pars=prepare(t,'cheap')
  for band,extra,cap in itertools.product([2,4,6],[0,2,4],[4,5,6,7,8,9]):
   tg,_=options(t,20,extra)
   q=one_fit(pars,[np.clip(y,-cap,cap) for y in tg],band)
   viable=q['sep_min']>=14 and q['sep_p05']>=15 and q['phase95']<=12 and q['peak_phase']<=18
   score=q['dv_mean']+.3*q['peak95']+.00032*q['n_burn']+.0015*q['phase95']+.005*max(0.,18-q['sep_p05'])
   # Seek extra clearance in the economical family, using the same costs.
   rows.append(dict(inner=inner,band=band,extra=extra,cap=cap,score=score,viable=viable,**q))
 table=pd.DataFrame(rows).sort_values(['viable','score','sep_min'],ascending=[False,True,False])
 save(table,'hybrid_grid.csv')
 print(table.head(9).round(4).to_string(index=False))
 print(table[table.viable & (table.band==4)].sort_values('sep_min',ascending=False).head(3).round(4).to_string(index=False))
def design():
 r=pd.read_csv('hybrid_grid.csv').query('viable and band==4').iloc[0]
 ts=hybrid(int(r.inner))
 tg,rec=options(ts,20,r.extra)
 for row in rec:row['target_s']=np.clip(row['target_s'],-r.cap,r.cap)
 plans=[dict((int(t),float(np.clip(u,-r.cap,r.cap))) for t,u in zip(q[:,0],x) if u!=0) for q,x in zip(ts,tg)]
 return r,ts,plans,rec
reused={'hybrid1':'economy','hybrid2':'econ2','hybrid3':'econ3','hybrid50':'econ50'}
def do(job):
 case,i=job
 draw=1 if case=='hybrid50' else int(case[-1])
 deg=50 if case=='hybrid50' else 32
 r,ts,p,rec=design()
 path=f'{case}/s{i}'
 s=make(path,i,draw,cycle=56,band=4,plan=p[i-1],settings=parameters('cheap')[i],degree=deg,override=ts[i-1])
 run(path,compact(s))
 q=np.loadtxt(path+'.dv')
 assert max(abs(q[:,6]))<100
 print(path,norm(q[:,3:6]).sum()*1000,np.max(abs(q[:,6])),flush=True)
if __name__=='__main__':
 if 'run' in sys.argv:
  r,ts,p,rec=design()
  save(rec,'hybrid_schedule.csv')
  pool(do,[(case,i) for case in reused for i in [3,4,5]],3)
 else:fit()

