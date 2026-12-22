from probe import *
from scipy.interpolate import CubicHermiteSpline, CubicSpline
def read(tag):
 return np.loadtxt(tag+'.txt',skiprows=1)
def aps(a):
 r=a[:,1:4];v=a[:,4:7];t=a[:,0];h=np.linalg.norm(r,axis=1)
 d=np.sum(r*v,axis=1)/h
 ids=np.flatnonzero((d[:-1]<0)&(d[1:]>=0))
 z=np.unique(np.r_[ids,ids+1])
 if len(z)<2:return np.array([]),np.array([])
 # locate each radial minimum between its bracketing output times
 c=CubicHermiteSpline(t[z],h[z]-1737.4,d[z])
 l=t[ids].copy();q=t[ids+1].copy()
 for j in range(28):
  b=(l+q)/2; m=c(b,1)<0;l[m]=b[m];q[~m]=b[~m]
 return b/86400,c(b)
def handle(tag):
 a=read(tag);t,h=aps(a)
 return a[-1,0]/86400,t,h
if __name__=='__main__':
 for j in range(60):
  tag=f'probe/p{j:02d}'
  if not Path(tag+'.run').exists() or 'Mission run completed.' not in Path(tag+'.run').read_text(errors='ignore'):continue
  last,t,h=handle(tag)
  print(j,round(last),round(h.min()),round(h.max()),' '.join(str(round(v)) for v in h[::30]))
