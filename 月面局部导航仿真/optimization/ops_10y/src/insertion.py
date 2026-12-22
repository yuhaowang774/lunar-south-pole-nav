from config import *
H=3600.
def stm(x,a,b):
 def rhs(t,y):
  r=x(t)[:3]
  n=norm(r)
  F=y.reshape(6,6)
  return np.vstack((F[3:], (mu/n**3)*(3*np.outer(r,r)/(n*n)-np.eye(3))@F[:3])).ravel()
 z=solve_ivp(rhs,(a,b),np.eye(6).ravel(),method='DOP853',rtol=2e-10,atol=1.e-11,max_step=900)
 assert z.success
 return z.y[:,-1].reshape(6,6)
def power(x):return (x[3:]@x[3:])/2-mu/norm(x[:3])
def shot(x,err,A,i,d,j,scale=1):
 od,g,scatter=noise(i,1,d,scale)
 # Feedback at departure, linearized two-impulse transfer to the nominal position.
 K=np.linalg.solve(A[:3,3:],A[:3,:3])
 u=-K@(err+od)[:3]-(err+od)[3:]
 real=u*(1+g)+scatter
 diff=A@(err+np.r_[np.zeros(3),real])
 od,g,scatter=noise(i,2,d,scale)
 z=diff+od
 v=x[3:];s=norm(v)
 # Post second impulse: match the reference velocity direction and remove the gravity potential bias.
 vcmd=np.sqrt(s*s+2*mu*(1/norm(x[:3]+z[:3])-1/norm(x[:3])))
 u2=-z[3:]+v*(vcmd/s-1)
 real2=u2*(1+g)+scatter
 diff[3:]+=real2
 return u,real,u2,real2,diff
def setup(i):
 a=readnom(i)
 x=make_interp_spline(a[:700,0],a[:700,1:7],k=5)
 ts=[1,3,6,12]
 e=np.stack([spline(readerr(i,d),np.array(ts)*H) for d in range(1,25)])-x(np.array(ts)*H)
 rows=[]
 for j,t0 in enumerate(ts):
  for length in [3,6,9,12,18,21,27]:
   t=t0*H;end=t+length*H
   if end>=a[699,0]:raise ValueError('short seed')
   A=stm(x,t,end)
   if np.linalg.cond(A[:3,3:])>1000:continue
   np.save(f'initial/F{i}_{t0}_{length}.npy',A)
   z=x(end);speed=norm(z[3:])
   for d,err in enumerate(e[:,j],1):
    u,b,v,c,diff=shot(z,err,A,i,d,j)
    rows.append(dict(sat=i,draw=d,start=t0,coast=length,dv1=norm(b)*1.e3,dv2=norm(c)*1.e3,dv=1.e3*(norm(b)+norm(c)),pos=norm(diff[:3])*1000,errV=norm(diff[3:])*1e6,
       phase=diff[:3]@z[3:]/speed**2,rate=-3*9750/mu*(power(z+diff)-power(z))*D,
       cond=np.linalg.cond(A[:3,3:]),speed=speed,**dict(zip(['ux','uy','uz'],b))))
 return rows
if __name__=='__main__':
 Path('initial').mkdir(exist_ok=True)
 rows=[]
 for i in range(1,9):rows+=setup(i)
 f=pd.DataFrame(rows)
 save(f,'insert.csv')
 # Train only on draws 4:24. Draws 1:3 are reserved for GMAT.
 b=f[f.draw>=4].groupby(['sat','start','coast']).agg(mean=('dv','mean'),p95=('dv',lambda q:np.percentile(q,95)),range95=('pos',lambda q:np.percentile(q,95)),rate95=('rate',lambda q:np.percentile(abs(q),95)),v95=('errV',lambda q:np.percentile(q,95)),cond=('cond','first')).reset_index()
 b['score']=b['mean']+.25*b.p95+.00025*b.range95+.015*b.rate95+.006*b.v95
 save(b,'insert_rank.csv')
 p=b.sort_values('score').drop_duplicates('sat').sort_values('sat')
 print(p.round(4).to_string(index=False))
 save(p,'insert_plan.csv')

