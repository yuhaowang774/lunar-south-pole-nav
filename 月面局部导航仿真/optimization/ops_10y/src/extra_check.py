from check import *
from verify import check
from verify import short
def pipeline():
 for case in ['guard1','econ2','econ3','econ50']:
  start=time.time()
  while not ready(case):
   if time.time()-start>4000:raise TimeoutError(case)
   time.sleep(10)
  if case=='guard1':
   while not Path(case+'/burns.csv').exists():time.sleep(3)
   tests=[]
   # The first burn is close to perilune for S5 and S8. Validate the velocity jump independently.
   for i in range(1,9):
    name=tag(case,i);t=dx(name)[0,0]
    tests.append(short(name,t,f'local/imp_s{i}',True))
   save(tests,'impulse.csv')
   continue
  if not Path(case+'/metrics.csv').exists():evaluate(case)
  check(case)
if __name__=='__main__':pipeline()

