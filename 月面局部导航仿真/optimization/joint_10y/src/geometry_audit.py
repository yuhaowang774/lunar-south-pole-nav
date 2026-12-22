"""Inspect the satellite only geometry behind unavailable minute samples, and compare the finalists."""
from diagnostics import *
def audit():
 win=groups()['nominal']
 z=np.load(win+'/minutes.npz')
 ids=np.flatnonzero(~z['ok'])
 tm=ids*60.
 assert len(ids)>0
 q=pd.read_csv('solution/design.csv')
 h=los(np.stack([spline(load(t),tm,slice(7,10)) for t in q.label]))
 output=[]
 for n,t in enumerate(tm):
  u=h[:,n]
  active=np.flatnonzero(u[:,3])
  y=u[active]
  sv=np.linalg.svd(y,compute_uv=False)
  cond=sv[0]/sv[-1] if len(sv)>=4 else np.inf
  p=np.linalg.pinv(y)
  gd=np.linalg.norm(p) if len(sv)>=4 else np.inf
  schur=np.linalg.det(y.T@y)/len(active) if len(active) else 0
  output.append([t/86400,when(t),len(active),'-'.join('S'+str(k+1) for k in active),cond,gd,schur])
 d=pd.DataFrame(output,columns=['day','UTC_est','visible','sat_list','cond_H','GDOP_svd','det_schur'])
 d.to_csv('weak_geometry.csv',index=False,float_format='%.14g',encoding='utf-8-sig')
 print(d.describe().round(6).to_string())
 rows=[]
 for r in pd.read_csv('solution/compare.csv').itertuples():
  s=pd.read_csv('catalogue.csv').loc[list(map(int,r.ids.split('-')))]
  for j,t in enumerate(s.itertuples()):
   rows.append([r.case,'S'+str(j+1),t.label,t.ECC,t.INC,t.RAAN,t.AOP,t.M,TA(t.ECC,t.M),t.hmin])
 save(pd.DataFrame(rows,columns=['case','sat','label','ECC','INC','RAAN','AOP','M','TA','hmin']),'finalist_elements')
if __name__=='__main__':audit()

