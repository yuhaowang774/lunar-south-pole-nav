from pathlib import Path
import numpy as np,pandas as pd
from scipy.interpolate import CubicSpline
from site_geometry import USER_POS,horizon_at,beacon_rows,beacons3,beacons6,sat_enu
from optimize_elfo import los
root=Path(__file__).resolve().parents[1]
out=root/'optimization'
raw=np.loadtxt('D:/gmat_work/elfo_body_v1/cert772_2_refined.txt',skiprows=1)
x=CubicSpline(raw[:,0],raw[:,1:].reshape(-1,8,3))(np.arange(80641)*60)
H=los(x)
az,el=sat_enu(x)
print('elev',el[H[:,:,3]>0].min(),el.max(),el[:1441].max())
print('range',np.linalg.norm(x-USER_POS,axis=2).max())
print('time',2*.772*np.sqrt(4902.8*9750)/299792.458*1000)
hopen=H.copy()
from site_geometry import east,north,up
u=x-USER_POS
u/=np.linalg.norm(u,axis=2,keepdims=True)
hopen[:,:,:3]=-u@np.stack([east,north,up]).T
hopen[:,:,3]=1
hopen[el<=5]=0
rows=[]; wt=[]
for nm,h,sites in [('open',hopen,[]),('pit',H,[]),('pit3',H,beacons3),('pit6',H,beacons6)]:
 n=len(sites)
 A=h.transpose(0,2,1)@h
 b=np.array(beacon_rows(sites)).reshape(-1,4)
 B=b.T@b
 def get(q):
  d=np.linalg.inv(q).diagonal(axis1=1,axis2=2)
  return np.sqrt(np.stack([d[:,:2].sum(1),d[:,2],d[:,:3].sum(1),d.sum(1)],1))
 dop=get(A+B)
 rows.append([nm,h[:,:,3].sum(1).mean()+n,*np.median(dop,0),np.percentile(dop[:,3],95),np.median(np.sqrt(np.linalg.cond(A+B)))])
 if nm in ['pit','pit3']:
  i=np.where(h[:,:,3]>0,el,999).argmin(1)
  bias=(np.linalg.inv(A+B*(5/1.3)**2)@h[np.arange(len(i)),i,:,None]*30)[:,:3,0]
  print('bias',nm,np.percentile(np.linalg.norm(bias,axis=1),[50,95]))
  baseline=pd.read_csv(out/'timeline_56d.csv')
  assert np.max(abs(dop[:,3]-baseline['GDOP'+str(n)]))<.00001
 for s in {'open':[4.8],'pit':[11,5],'pit3':[5,2.5],'pit6':[5]}[nm]:
  vals=get(A/s**2+B/1.3**2)
  wt.append([nm,s,*np.median(dop[:,:2],0),*np.median(vals[:,:3],0),np.percentile(vals[:,2],95)])
for data,cols,name in [(rows,'case sources HDOP VDOP PDOP GDOP G95 cond','geometry56'),(wt,'case sigma HDOP VDOP H V D3 P95','weighted56')]:
 df=pd.DataFrame(data,columns=cols.split());print(df.round(4));df.to_csv(out/(name+'.csv'),index=False)
