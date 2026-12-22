"""Paired ten-year injection tests on the four-plane alternative, sharing initial conditions if identical."""
from validate import *
design=pd.read_csv('alt_design.csv')
main,x0,noise=inputs()
# Keep the same error vectors on all five shared trajectories. Draw 8 maps to S7, draw 7 maps to S8.
mapping=[0,1,2,3,4,5,7,6]
assert sorted(mapping)==list(range(8))
assert sum(t==main.label[mapping[i]] for i,t in enumerate(design.label))==5
jobs=[];rows=[];alltags=[]
for d in range(3):
 tags=[]
 for i,raw in enumerate(design.label):
  j=mapping[i];x=load(raw)[0,1:7]+noise[d,j]
  if raw==main.label[j]:
   tag=f'error/d{d+1:02d}/s{j+1}'
  else:
   tag=f'alt_error/d{d+1:02d}/s{i+1}'
   jobs.append((tag,x,3653,32,1.e-10,1500))
  rows.append([d+1,i+1,j+1,raw,tag,*(noise[d,j]*1000),*x])
  tags.append(tag)
 alltags.append(tags)
save(pd.DataFrame(rows,columns=['draw','sat','noise_source_sat','raw','tag','dx_m','dy_m','dz_m','dvx_mps','dvy_mps','dvz_mps','x_km','y_km','z_km','vx_kps','vy_kps','vz_kps']),'alt_errors')
pool(one,jobs,3)
names=[]
for i,tags in enumerate(alltags):
 name=f'alt_error/d{i+1:02d}';names.append(name)
 until=time.time()+3600
 while not Path(f'error/d{i+1:02d}/performance.csv').exists():
  if time.time()>until:raise TimeoutError('waiting for original draw')
  time.sleep(10)
 for j,t in enumerate(tags):assert np.max(abs(load(t)[0,1:7]-rows[8*i+j][-6:]))<1.e-6
 evaluate(name,tags)
subprocess.run([sys.executable,'verify_events.py',*names],check=True)
