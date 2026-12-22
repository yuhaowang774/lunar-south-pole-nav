"""Validate the feedback law from the pre-burn GMAT states and independent recomputation of each command."""
from config import *
def audit():
 rows=[]
 for folder in [p for p in root.iterdir() if p.is_dir() and (p/'metrics.csv').exists()]:
  for p in sorted(folder.glob('s*.dv')):
   i=int(p.stem[1:]);case=folder.name
   d={'guard2':2,'guard3':3,'econ2':2,'econ3':3,'hybrid2':2,'hybrid3':3}.get(case,1)
   if case in ('stress','fallback'):d=23 if i==5 else 9
   a=np.load(p.with_suffix('.npy'),mmap_mode='r');b=np.loadtxt(p);apo=np.load('apo%d.npy'%i)
   err=[];lead_diff=[]
   for j,v in enumerate(b[2:],2):
    t=v[0]
    state=a[np.searchsorted(a[:,0],t-.01),1:7]
    target=apo[apo[:,0]==t][0,1:]
    dt=(b[j+1,0] if j<len(b)-1 else T)-t
    od,g,sig=noise(i,t,d)
    state=state+od
    track=target[3:]
    delay=(state[:3]-target[:3])@track/(track@track)
    E=.5*state[3:]@state[3:]-mu/norm(state[:3])
    base=.5*track@track-mu/norm(target[:3])
    sma=-mu/(2*base)
    cmd=((delay-v[8])*mu/(3*dt*sma)-(E-base))/norm(track)
    vec=cmd*track/norm(track)*(1+g)+sig if v[2]>0 else np.zeros(3)
    err.append(norm(vec-v[3:6])*1.e6)
    lead_diff.append(abs(delay-v[6]))
    threshold=1 if case=='plain' else 4
    if v[2]!=4:assert (abs(cmd)*norm(track)*3*dt*sma/mu>threshold)==(v[2]==3)
   rows.append(dict(case=case,sat=i,draw=d,checks=len(err),max_command_difference_mmps=max(err),max_phase_difference_sec=max(lead_diff)))
 out=pd.DataFrame(rows)
 save(out,'command_validation.csv')
 print(len(out),out.checks.sum(),out.iloc[:,-2:].max().to_string())
 assert out.max_command_difference_mmps.max()<1e-3 and out.max_phase_difference_sec.max()<1e-3
if __name__=='__main__':audit()

