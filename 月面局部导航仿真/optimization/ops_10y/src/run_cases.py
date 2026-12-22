from optimize import *
from compact import compact
cases={
'plain':('balanced',28,1,0,0,1,32,False),
'economy':('cheap',56,4,0,0,1,32,False),
'guard1':('cheap',28,4,20,2,1,32,False),
'guard2':('cheap',28,4,20,2,2,32,False),
'guard3':('cheap',28,4,20,2,3,32,False),
'higher':('cheap',28,4,20,2,1,50,False),
'noavoid':('cheap',28,4,0,0,1,32,False),
'tighter':('cheap',28,4,20,2,1,32,True)}
def single(name,i):
 key,cyc,band,guard,extra,d,deg,tight=cases[name]
 ps,rec=policy(key,cyc,guard,extra)
 path=f'{name}/s{i}'
 s=make(path,i,d,cycle=cyc,band=band,plan=ps[i-1],degree=deg,tight=tight,settings=parameters(key)[i])
 return path,s if name=='plain' else compact(s)
def compute(job):
 name,i=job
 path,s=single(name,i)
 run(path,s)
 v=np.loadtxt(path+'.dv',ndmin=2)
 assert abs(v[:,0]-(v[:,1]-31375.500428638676)*D).max()<.1, path
 assert np.max(abs(v[:,6]))<500,(path,v[np.argmax(abs(v[:,6]))])
 print(path,'burns',sum(v[:,2]!=0),'dv',norm(v[:,3:6]).sum()*1000,'max phase',abs(v[:,6]).max(),flush=True)
def run_cases(n,names):
 save([dict(case=k,**dict(zip('insertion cycle band guard extra draw degree tight'.split(),v))) for k,v in cases.items()],'cases.csv')
 jobs=[]
 for name in names:
  if name=='noavoid':sats=[3,4,5]
  else:sats=range(1,9)
  jobs+=[(name,i) for i in sats]
 pool(compute,jobs,n)
if __name__=='__main__':run_cases(int(sys.argv[1]),sys.argv[2:])

