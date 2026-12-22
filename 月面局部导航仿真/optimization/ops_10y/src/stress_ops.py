from hybrid import design
from optimize import *
from compact import compact
def main():
 r,ts,p,rec=design()
 def one(pair):
  i,draw=pair
  name=f'stress/s{i}'
  s=make(name,i,draw,cycle=56,band=4,plan=p[i-1],settings=parameters('cheap')[i],degree=32,override=ts[i-1])
  run(name,compact(s))
 pool(one,[(5,23),(8,9)],2)
 from check import evaluate
 from verify import check
 evaluate('stress')
 check('stress')
if __name__=='__main__':main()

