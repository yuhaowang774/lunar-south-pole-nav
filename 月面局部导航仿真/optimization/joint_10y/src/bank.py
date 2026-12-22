from util import *
from scipy.optimize import minimize
def fit(j):
 test=gen()[j*3:j*3+3]
 d=[handle(f'probe/p{k:02d}') for k in range(3*j,3*j+3)]
 stop=min(x[0] for x in d)
 grid=np.arange(2,stop-1)
 if stop<75:return np.zeros(2)
 vals=np.array([np.interp(grid,t,h) for last,t,h in d])
 def cost(x):
  h=vals[0]+x[0]*(vals[1]-vals[0])/1.7+x[1]*(vals[2]-vals[0])/3.3
  return np.std(h)+.2*max(0,330-np.min(h))+.025*max(0,np.mean(h)-760)+.8*np.linalg.norm(x)
 res=minimize(cost,[0.,0.],method='Powell',bounds=[(-3.,3.),(-4.5,4.5)])
 return res.x
def seed(j):
 trial=gen()[j*3]
 e,i,w,O,M=trial
 di,dw=fit(j)
 v=[]
 i0,w0=analytic(e,O,j//10)
 for k in range(4):
  e1=e+[.013,.013,.013,.013][k]
  i1,w1=analytic(e1,O,j//10)
  v.append([e1,i1+di,w1+dw,O,(M+k*90)%360])
 print(j,'di/dw',round(di,2),round(dw,2),'final',np.round(v[0],3),flush=True)
 return v
def runner(job):
 j,el=job
 run(f'bank/b{j:03d}',el)
def build(J):
 out=[]
 for j in J:
  while not all(Path(f'probe/p{k:02d}.run').exists() and 'Mission run completed' in Path(f'probe/p{k:02d}.run').read_text(errors='ignore') for k in range(3*j,3*j+3)):
   time.sleep(1)
  v=seed(j)
  np.savetxt(f'family_{j:02d}.csv',v,delimiter=',',header=','.join(EL),fmt='%.12f')
  out.extend((j*4+k,v[k]) for k in range(4))
 return out
if __name__=='__main__':
 start,end,n=map(int,sys.argv[1:4])
 with concurrent.futures.ThreadPoolExecutor(n) as pool:
  fut=[]
  for j in range(start,end):
   for job in build([j]):fut.append(pool.submit(runner,job))
  for f in fut:f.result()
