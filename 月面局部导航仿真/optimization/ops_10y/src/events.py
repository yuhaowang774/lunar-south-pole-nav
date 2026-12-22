from config import *
from numba import njit
@njit(cache=True)
def windows(a,b,limit):
 z=[]
 for j in range(len(a)-1):
  x=a[j,0]-b[j,0];y=a[j,1]-b[j,1];w=a[j,2]-b[j,2]
  if x*x+y*y+w*w>(limit+320.)**2:continue
  u=a[j+1,0]-b[j+1,0]-x;v=a[j+1,1]-b[j+1,1]-y;q=a[j+1,2]-b[j+1,2]-w
  f=min(1.,max(0.,-(x*u+y*v+w*q)/(u*u+v*v+q*q+1.e-24)))
  if (x+f*u)**2+(y+f*v)**2+(w+f*q)**2<limit*limit:
   z.append((j+f)*60.)
 return z
def interpolate(a,t):
 j=np.searchsorted(a[:,0],t)
 z=a[max(j-16,0):j+16]
 return make_interp_spline(z[:,0]-t,z[:,1:4],k=5)
def local(a,b,t):
 X=interpolate(a,t);Y=interpolate(b,t)
 res=minimize_scalar(lambda dt:norm(X(dt)-Y(dt)),bounds=(max(-120,-t),min(120,T-t)),method='bounded')
 s=res.x;v=X(s,1);w=Y(s,1)
 u=v-w;u/=norm(u)
 h=X(s)-Y(s)
 k=v-(v@u)*u
 return dict(t=t+s,distance=norm(h),along=k@h/norm(k),lateral=norm(np.cross(h,k))/norm(k),sensitivity=norm(k),relative=norm(v-w))
def all_events(aa,limit=100,step=35):
 rows=[]
 for j in range(0,3653,step):
  t=np.arange(j*1440,min(3653,j+step)*1440+1)*60.
  pos=[spline(a,t,slice(1,4)) for a in aa]
  for i,k in itertools.combinations(range(8),2):
   z=windows(pos[i],pos[k],limit+2)
   last=-1e8
   for s in z:
    sec=s+t[0]
    if sec<last+90:continue
    r=local(aa[i],aa[k],sec)
    last=r['t']
    if abs(last-sec)>119.9:continue
    if r['distance']<=limit:rows.append(dict(i=i+1,j=k+1,**r))
 return pd.DataFrame(rows).sort_values('t').drop_duplicates(['i','j','t'])
if __name__=='__main__':
 f=all_events([readnom(i) for i in range(1,9)],150)
 f=f.loc[~((f.i==f.i.shift())&(f.j==f.j.shift())&(f.t.diff()<2))]
 save(f,'encounters.csv')
 print(len(f),f.nsmallest(18,'distance').round(4).to_string(index=False))

