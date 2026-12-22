from check import *
from verify import check
if __name__=='__main__':
 for case in ('hybrid1','hybrid2','hybrid3','hybrid50'):
  start=time.time()
  while not ready(case) or not Path({'hybrid1':'economy','hybrid2':'econ2','hybrid3':'econ3','hybrid50':'econ50'}[case]+'/metrics.csv').exists():
   if time.time()-start>4000:raise TimeoutError(case)
   time.sleep(15)
  if not Path(case+'/metrics.csv').exists():evaluate(case)
  check(case)

