from probe import *
if __name__=='__main__':
 rows=[]
 for j in [0,2,4,5,7,9,10,11,13,15,17,19]:
  e,i,w,O,M=np.loadtxt(f'family_{j:02d}.csv',delimiter=',')[0]
  e1=.773 if j%2 else .777
  i0,w0=analytic(e,O,j//10)
  i1,w1=analytic(e1,O,j//10)
  rows.append([e1,i+i1-i0+(.28 if j%2 else -.22),w+w1-w0+(.48 if j%2 else -.44),O,(M+30+j*24)%360])
 for k in range(4):
  e,i,w,O,M=np.loadtxt('family_01.csv',delimiter=',')[k]
  rows.append([e,i,w,O,(M+45)%360])
 for j in [0,1,5,6,10,11,15,16]:
  e,i,w,O,M=np.loadtxt(f'family_{j:02d}.csv',delimiter=',')[0]
  rows.append([e-.01,i+(-.35 if j<10 else .35),w-.6,O,(M+148)%360])
 np.savetxt('extra.csv',rows,delimiter=',',header=','.join(EL),fmt='%.12f')
 pool(lambda j:run(f'extra/e{j:03d}',rows[j]),range(len(rows)),3)
