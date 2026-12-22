from config import *
pplan=pd.read_csv('insert_plan.csv')
choices=pd.read_csv('insert.csv')
axes=['X','Y','Z','VX','VY','VZ']
def f(v):return f'{v:.20f}'
def init(i,draw,settings=None):
 if settings is None:
  rec=pplan.iloc[i-1]
  a,b=int(rec.start),int(rec.coast)
 else:a,b=settings
 c=choices[(choices.sat==i)&(choices.start==a)&(choices.coast==b)&(choices.draw==draw)].iloc[0]
 start=a*3600;end=(a+b)*3600
 return start,end,np.array([c.ux,c.uy,c.uz]),spline(readnom(i),[end])[0]
def schedule(i,cycle,end,Tend):
 a=np.load(f'apo{i}.npy')
 k=np.searchsorted(a[:,0],(end+1*D))
 x=a[k::cycle]
 return x[x[:,0]+2*D<Tend]
def make(name,i,draw,cycle=28,band=0,plan=None,degree=32,tight=False,days=3653,settings=None,scale=1.,bias=0,override=None):
 s=template(name,i,draw,degree,tight)
 if bias:s=s.replace('NavSat.Cr = 1.4;',f'NavSat.Cr = {1.4*(1+bias):.10f};')
 s+=f"""
Create ImpulsiveBurn Adjust;
GMAT Adjust.CoordinateSystem = MoonInertial;
GMAT Adjust.DecrementMass = false;
Create Variable rx ry rz ux uy uz rr vv magcmd delay energy coeff want cmd dx dy dz epoch action;
Create ReportFile Costs;
GMAT Costs.Filename = '{root.as_posix()}/{name}.dv';
GMAT Costs.Precision = 16;
GMAT Costs.FixedWidth = false;
GMAT Costs.WriteHeaders = false;

BeginMissionSequence;
"""
 start,end,b0,x=init(i,draw,settings)
 stop=days*D
 sched=schedule(i,cycle,end,stop) if override is None else override
 targets=plan if plan else {}
 def prop(t):
  return f"Propagate MoonProp(NavSat) {{NavSat.ElapsedSecs = {int(t)}, NavSat.Luna.RMAG = 1737.4}};\n"
 def measure(od):
  s=''.join(f'GMAT {v} = NavSat.MoonInertial.{key} + ({f(q)});\n' for key,v,q in zip(axes,['rx','ry','rz','ux','uy','uz'],od))
  s+='GMAT rr = sqrt(rx*rx+ry*ry+rz*rz);\nGMAT vv = ux*ux+uy*uy+uz*uz;\n'
  return s
 def fire(vec,mode):
  a=''.join(f'GMAT {var} = {v};\nGMAT Adjust.Element{k} = {var};\n' for k,(var,v) in enumerate(zip(['dx','dy','dz'],vec),1))
  a+="Maneuver Adjust(NavSat);\n"
  return a+f"GMAT action = {mode};\n"
 def record(t):
  return f"GMAT epoch = {int(t)};\nReport Costs epoch NavSat.A1ModJulian action dx dy dz delay energy want cmd;\n"
 s+=prop(start)+fire([f(v) for v in b0],1)+record(start)
 od,g,sig=noise(i,2,draw,scale)
 s+=prop(end-start)+measure(od)
 R=norm(x[:3]);v=norm(x[3:])
 s+=f"GMAT coeff = sqrt({f(v*v)}+{f(2*mu)}*(1/rr-1/{f(R)}))/{f(v)};\n"
 s+=fire([f'(({f(q)})*coeff-{var})*{f(1+g)}+({f(j)})' for q,var,j in zip(x[3:],['ux','uy','uz'],sig)],2)+record(end)
 old=end
 prev=False
 for m,r in enumerate(sched):
  t=r[0];dt=(sched[m+1,0] if m+1<len(sched) else stop)-t
  # The phase target is the desired equivalent lead, in seconds, at the next decision epoch.
  want=targets.get(int(t),0.)
  mode=4 if abs(want)>1e-7 or prev else 3
  prev=abs(want)>1e-7
  v=norm(r[4:]);R=norm(r[1:4]);a=1/(2/R-v*v/mu)
  od,g,sig=noise(i,int(t),draw,scale)
  s+=prop(t-old)+measure(od);old=t
  expr='+'.join(f'({q}-({f(w)}))*({f(z/v**2)})' for q,w,z in zip(['rx','ry','rz'],r[1:4],r[4:]))
  s+=f'GMAT delay = {expr};\nGMAT energy = 0.5*(vv-{f(v*v)})-{f(mu)}*(1/rr-1/{f(R)});\nGMAT want = {f(want)};\n'
  s+=f'GMAT cmd = ((delay-want)*{f(mu/(3*a*dt))}-energy)/{f(v)};\n'
  threshold=0 if mode==4 else band*mu/(3*a*dt*v)
  s+=f'GMAT magcmd = abs(cmd);\nIf magcmd > {f(threshold)}\n'
  s+=fire([f'cmd*({f(q/v*(1+g))})+({f(z)})' for q,z in zip(r[4:],sig)],mode)
  s+='Else\nGMAT action = 0;\nGMAT dx = 0;\nGMAT dy = 0;\nGMAT dz = 0;\nEndIf;\n'+record(t)
 s+=prop(stop-old)
 return s
def launch(job):
 name,i,draw,kw=job
 body=make(name,i,draw,**kw)
 run(name,body)
if __name__=='__main__':launch(('test/s3',3,1,dict(days=92,band=1.)))



