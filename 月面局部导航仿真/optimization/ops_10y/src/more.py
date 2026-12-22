import run_cases as rc
from config import *
rc.cases.update(econ2=('cheap',56,4,0,0,2,32,False),econ3=('cheap',56,4,0,0,3,32,False),econ50=('cheap',56,4,0,0,1,50,False))
if __name__=='__main__':
 jobs=[(case,i) for case in ['econ2','econ3','econ50'] for i in range(1,9)]
 save([dict(case=k,**dict(zip('insertion cycle band guard extra draw degree tight'.split(),v))) for k,v in rc.cases.items()],'cases.csv')
 pool(rc.compute,jobs,4)

