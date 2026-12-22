"""Check the balanced prograde 4-plane finalist under the 50x50 gravity model, using shared arcs."""
from finalists import *
if __name__=='__main__':
 tab=pd.read_csv('solution/compare.csv')
 row=tab[(tab.planes==4)&(tab.sat_min>=4)].sort_values('Jfull').iloc[0]
 a=pd.read_csv('catalogue.csv').loc[ids(row.ids)].copy()
 a.insert(0,'sat',[f'S{i+1}' for i in range(8)])
 a['TA']=[TA(e,m) for e,m in zip(a.ECC,a.M)]
 assert all(a.INC<90) and (a.groupby('plane').size()==2).all()
 orig=pd.read_csv('solution/design.csv')
 alt=[];jobs=[]
 for i,rec in enumerate(a.itertuples()):
  if rec.label in orig.label.values:
   s=orig[orig.label==rec.label].index[0]+1
   tag=f'higher/s{s}'
  else:
   tag=f'alt/s{i+1}'
   jobs.append((tag,a[EL].iloc[i].to_numpy(),rec.label))
  alt.append(tag)
 a['higher_tag']=alt
 a['nominal_case']=row['case']
 save(a,'alt_design')
 pool(lambda z:run(z[0],z[1],deg=50,exact=z[2]),jobs,3)
 wait_until=time.time()+2500
 while not Path('higher/performance.csv').exists():
  if time.time()>wait_until:raise TimeoutError('higher run not finished')
  time.sleep(10)
 for tag,raw in zip(alt,a.label):assert np.max(abs(load(tag)[0]-load(raw)[0]))<1e-6
 evaluate('alt',alt)
 subprocess.run([sys.executable,'verify_events.py','alt',row['case']],check=True)

