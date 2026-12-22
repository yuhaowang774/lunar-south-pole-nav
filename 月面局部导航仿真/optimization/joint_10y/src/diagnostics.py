"""Per-minute coverage, slow variables, osculating phase drift and site/trajectory cross-checks."""
from analyse import *
from site_geometry import USER_POS,USER_LAT,USER_LON,USER_H,horizon,beacons3

def groups():
 win=Path('solution/winner.txt').read_text()
 return {'base':'base','nominal':win,'higher':'higher','tight':'tight','no_srp':'no_srp',
         **{f'error{j}':f'error/d{j:02d}' for j in range(1,4)}}
def named(s):return next((k for k,v in groups().items() if v==s),s)
def phase(tag):
 a=load(tag)
 # Use six-hour spacing. GMAT Keplerian elements are relative to the central body.
 t=np.arange(0,3653*4+1)*21600.
 r=spline(a,t,slice(1,4));v=spline(a,t,slice(4,7))
 radius=np.linalg.norm(r,axis=1)
 A=1/(2/radius-(v*v).sum(1)/mu)
 ec=1-radius/A;es=(r*v).sum(1)/np.sqrt(mu*A)
 M=np.arctan2(es,ec)-es
 return np.unwrap(M),r,A
def geometry_detail(case,folder):
 q=np.load(folder+'/minutes.npz')
 v=q['vs']; ok=q['ok']; p=q['p10']; gg=q['gg'];vv=q['vv']
 perf=pd.read_csv(folder+'/performance.csv')
 rows=[]
 for _,r in perf.iterrows():
  year=int(r.year);lo=0 if r.kind=='total' else YEARS[year-1]
  ix=slice(lo*1440,YEARS[year]*1440+1)
  s=v[ix]
  out=dict(**r.to_dict(),alias=case,ge4=100*np.mean(s>=4),below4=int(np.sum(s<4)),below5=int(np.sum(s<5)),
   longest_below4=longest(s<4),longest_below5=longest(s<5),**{'n'+str(j):int((s==j).sum()) for j in range(9)})
  assert abs(r.ge5-100*np.mean(s>=5))<1.e-7
  assert abs(r.pdop10-100*p[ix].mean())<1.e-7
  assert abs(r.sat_avail-100*ok[ix].mean())<1.e-7
  assert abs(r.sat_min-s.min())<1.e-7
  assert sum(out['n'+str(j)] for j in range(9))==len(s)==r.samples
  rows.append(out)
 return pd.DataFrame(rows)

def study():
 save(pd.DataFrame(beacons3),'beacons')
 save(pd.DataFrame(dict(az_left=np.arange(720)*.5,horizon_deg=horizon)),'horizon')
 save(pd.DataFrame([[USER_LAT,USER_LON,USER_H,*USER_POS]],columns=['lat_deg','lon_deg','height_km','x_km','y_km','z_km']),'site')
 perf=[];apsis=[];mean=[];inits=[];dm=[];allorbs=[];close=[]
 tags=list(pd.read_csv('solution/design.csv').label)
 nominal=[phase(t) for t in tags]
 for case,folder in groups().items():
  orbs=pd.read_csv(folder+'/orbits.csv')
  orbs.insert(0,'alias',case)
  orbs.insert(1,'sat',[f'S{i+1}' for i in range(8)])
  allorbs.append(orbs)
  if not Path(folder+'/performance.csv').exists():continue
  perf.append(geometry_detail(case,folder))
  near=pd.read_csv(folder+'/close.csv')
  near.insert(0,'alias',case)
  close.append(near)
  for j,tag in enumerate(orbs.tag):
   a=load(tag)
   assert abs(a[-1,0]-3653*86400.)<.01
   if case in ['nominal','higher','no_srp','tight']:
    if case!='nominal':assert np.linalg.norm(load(tags[j])[0,1:7]-a[0,1:7])<1.e-7
    inits.append([case,j+1,tag,*a[0,1:7]])
   if case in ['nominal','base','higher']:
    tp,h=np.load(tag+'.peri.npy').T
    apsis.append(pd.DataFrame(dict(alias=case,sat=j+1,day=tp,hp_km=h)))
    e,w=np.load(tag+'.mean.npy').T
    mean.append(pd.DataFrame(dict(alias=case,sat=j+1,start_day=np.arange(len(e)),e28=e,w28=w)))
   if case not in ['nominal','base']:
    m,r,ac=phase(tag);m0,r0,a0=nominal[j]
    delta=np.degrees(m-m0)
    delta-=360*np.round(delta[0]/360)
    for d in [0,7,28,56,180,*YEARS[1:]]:
     k=d*4
     dm.append([case,j+1,d,delta[k],(delta[k]+180)%360-180,np.linalg.norm(r[k]-r0[k]),ac[k]-a0[k]])
 save(pd.DataFrame(dm,columns=['alias','sat','day','dM_unwrapped_deg','dM_wrapped_deg','delta_position_km','da_km']),'phase_differences')
 save(pd.DataFrame(inits,columns=['alias','sat','tag','x_km','y_km','z_km','vx_kps','vy_kps','vz_kps']),'initial_states')
 for data,out in [(perf,'navigation'),(apsis,'perilunes'),(mean,'rolling'),(allorbs,'allorbits'),(close,'approaches')]:
  save(pd.concat(data,ignore_index=True),out)
 events=pd.concat([pd.read_csv(p) for p in sorted(Path().glob('events_*.csv'))],ignore_index=True)
 events['alias']=events['case'].map(named)
 events=events[events.alias.isin(groups())].drop_duplicates(['alias','kind'],keep='last')
 assert len(events)==2*len(perf),events
 save(events,'checks_1s')
 print('Maximum event residual (m):',events.delta_m.abs().max())
 print(pd.concat(perf).query("kind=='total' and year==10")[['alias','hp_min','sep','sat_min','ge5','ge4','sat_avail','v50','g50']].to_string(index=False))
if __name__=='__main__':study()

