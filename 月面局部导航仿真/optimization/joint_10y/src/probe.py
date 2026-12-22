from common import *
def analytic(e,O,retro):
 n=np.array([-.02964133,-.05601359,.99798991])
 r=np.radians(O)
 k=np.dot([np.sin(r),-np.cos(r),0],n)
 i=np.arctan2(k,n[2])+np.arccos((1-2*retro)*np.sqrt(.6*(1-e*e))/np.hypot(k,n[2]))
 w=np.arctan2(n[2]*np.sin(i)-k*np.cos(i),np.dot(n,[np.cos(r),np.sin(r),0]))
 return np.degrees(i),np.degrees(w)
def gen():
 out=[]
 for j in range(20):
  retro=j//10
  O=(36*(j%10)+retro*18)%360
  e=[.744,.758,.732,.752,.742][(j*3)%5]
  i,w=analytic(e,O,retro)
  for di,dw in [(0,0),(1.7,0),(0,3.3)]:
   out.append([e,i+di,w+dw,O,(j*95+25)%360])
 return np.array(out)
if __name__=='__main__':
 probes=gen()
 np.savetxt('probes.csv',probes,delimiter=',',header=','.join(EL))
 pool(lambda j:run(f'probe/p{j:02d}',probes[j],deg=8,step=2100,tol=2e-10,days=220),range(len(probes)),7)
