from hybrid import design
from optimize import *
from compact import compact
if __name__=='__main__':
 # Ex-post contingency trial. Only S5 in the stress case changes cadence.
 a=np.load('stress/s5.npy',mmap_mode='r')
 t=22*3600;state=a[np.argmin(abs(a[:,0]-t)),1:7]
 residual=norm((state+noise(5,2,23)[0]-spline(readnom(5),[t])[0])[:3])*1e3
 assert residual>500
 print('S5 estimated position residual (m)',residual,flush=True)
 r,_,p,_=design()
 path='fallback/s5'
 s=make(path,5,23,cycle=28,band=4,plan=p[4],settings=parameters('cheap')[5],degree=32)
 run(path,compact(s))
 from check import evaluate
 from verify import check
 evaluate('fallback')
 check('fallback')

