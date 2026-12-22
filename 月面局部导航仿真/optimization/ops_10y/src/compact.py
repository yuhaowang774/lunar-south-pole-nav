"""Turn repeated GMAT feedback commands into an equivalent single array-driven For loop."""
from config import *
def compact(s):
 parts=s.split('Propagate MoonProp(NavSat)')
 if len(parts)<5:return s
 start='Propagate MoonProp(NavSat)'.join(parts[:3])
 last='Propagate MoonProp(NavSat)'+parts[-1]
 blocks=['Propagate MoonProp(NavSat)'+b for b in parts[3:-1]]
 # Nominal and noise constants are immutable GMAT array elements initialized before the mission.
 pattern=r'(?<![\w.])(?:\d+\.\d+|\d+)(?![\w.])'
 def parse(b):
  b=b.replace('-(-','-(-')
  b=re.sub(r'\((-?[0-9]+\.[0-9]+)\)',r'[@\1]',b)
  b=re.sub(r'\[@(-?[0-9.]+)\]',lambda z:'('+('+' if z[1][0]!='-' else '')+z[1]+')',b)
  b=b.replace('= -','= -')
  b=re.sub(r'GMAT want = ([^;]+);',lambda m:'GMAT want = ('+('+' if m[1][0]!='-' else '')+m[1]+');',b)
  vec=[]
  def slot(match):
   vec.append(float(match[0]))
   return '@'+str(len(vec)-1)+'@'
  raw=re.sub(r'(?<=\()[+-]\d+\.\d+|'+pattern,slot,b)
  return raw,vec
 raw,vals=zip(*(parse(b) for b in blocks))
 if len(set(raw))>1:
  import difflib
  raise ValueError('\n'.join(difflib.unified_diff(raw[0].splitlines(),next(k for k in raw if k!=raw[0]).splitlines())))
 z=np.array(vals)
 slots={};col=[]
 for k,a in enumerate(z.T):
  if np.ptp(a)==0 and k>0:
   slots[k]=f'{a[0]:.20f}' if a[0]%1 else str(int(a[0]))
   continue
  col.append(a);slots[k]='OpsData(indexOp,'+str(len(col))+')'
 body=re.sub(r'@(\d+)@',lambda m:slots[int(m[1])],raw[0])
 body=body.replace('Propagate MoonProp(NavSat) {NavSat.ElapsedSecs = OpsData(indexOp,1),','GMAT segment = OpsData(indexOp,1);\nPropagate MoonProp(NavSat) {NavSat.ElapsedSecs = segment,')
 # A relational test in GMAT accepts scalar variables directly.
 body=re.sub(r'If magcmd > (OpsData[^\n]+)',r'GMAT cutoff = \1;\nIf magcmd > cutoff',body)
 intro=f'Create Variable indexOp segment cutoff;\nCreate Array OpsData[{len(z)},{len(col)}];\n'
 for i,row in enumerate(np.array(col).T,1):
  intro+=''.join(f'GMAT OpsData({i},{j}) = {v:.20f};\n' for j,v in enumerate(row,1))
 start=start.replace('BeginMissionSequence;',intro+'\nBeginMissionSequence;')
 return start+f'For indexOp = 1:1:{len(z)};\n'+body+'EndFor;\n'+last
if __name__=='__main__':
 from control import make
 s=compact(make('test/compact',3,1,days=92,band=1))
 run('test/compact',s)
 p=np.loadtxt('test/s3.dv')
 q=np.loadtxt('test/compact.dv')
 print(np.max(np.abs(p-q),axis=0))

