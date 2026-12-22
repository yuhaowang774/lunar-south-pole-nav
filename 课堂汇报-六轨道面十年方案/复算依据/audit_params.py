"""Rerank eligible catalogue entries, check ten-year records and reproduce the 16:45 and common-view examples.
Use --sim to point to 月面局部导航仿真. Use --out to point to the output from recompute.py, draw 1 with --media.
"""
from pathlib import Path
import sys,argparse
import numpy as np,pandas as pd
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--sim',required=True,type=Path)
p.add_argument('--out',required=True,type=Path)
a=p.parse_args()
s=a.sim.resolve();dest=a.out.resolve()
j=s/'optimization/joint_10y';ops=s/'optimization/ops_10y'
read=pd.read_csv
comp=read(j/'search/compare.csv');cat=read(j/'search/catalogue.csv').set_index('id')
ct=read(j/'search/counts.csv')
assert len(comp)==11 and len(cat)==112 and ct.sampled.sum()==142763
ok=comp[(comp.hp_min>=100)&(comp.sep>=10)&(comp.sat_min>=4)&(comp.v50<1.8)&(comp.g50<2.5)].sort_values('Jfull').copy()
assert len(ok)==6
def penalty(letters):
    f=cat.loc[[int(x) for x in letters.split('-')]]
    return np.mean(.5*f.delta_e+.002*f.delta_w+.0007*np.maximum(0.,180.-f.hmin))
ok['P']=ok.ids.apply(penalty)
ok['f5']=1-ok.ge5/100
ok['L']=np.maximum(20-ok.sep,0)
ok['J_recalculated']=.5*(ok.v95+ok.g95)+3*ok.f5+ok.P+.015*ok.L
assert np.allclose(ok.J_recalculated,ok.Jfull,atol=2e-8,rtol=0),(ok.J_recalculated-ok.Jfull)
a,b=ok.iloc[:2].itertuples()
assert a.case=='solution/rank_0' and a.planes==6
print('difference',b.Jfull-a.Jfull,'rel %',(b.Jfull-a.Jfull)*100/b.Jfull)
cut=.015+(b.Jfull-a.Jfull)/(a.L-b.L)
ok['J_at_0016']=ok.Jfull+.001*ok.L
print('break-even distance coefficient',cut)
print(ok[['case','planes','P','Jfull','J_recalculated','J_at_0016']])
ok.to_csv(dest/'rank_audit.csv',index=False)
opsdata=read(ops/'data/comparison.csv').set_index('case')
unctrl=read(j/'data/navigation.csv').query("kind=='total' & year==10").set_index('case')
rows=[]
for n in range(1,4):
    u=unctrl.loc[f'error/d0{n}'];z=opsdata.loc[f'hybrid{n}']
    rows.append([n,u.sep,z.sep_km,u.sat_min,z.sat_min,u.ge5,z.ge5,z.sat_avail,round(z.samples*(1-z.sat_avail/100)),z.pdop10,z.min_alt_km,z.v50,z.g50,z.g95,z.burns])
f=pd.DataFrame(rows,columns='draw free_km controlled_km free_min controlled_min free_pct5 controlled_pct5 sat_avail_pct flagged pdop_le10_pct altitude_km V50 G50 G95 burns'.split())
print(f.to_string(index=False))
f.to_csv(dest/'paired.csv',index=False)
for name,keys in [('56',['economy','econ2','econ3']),('56/28',['hybrid1','hybrid2','hybrid3']),('28',['guard1','guard2','guard3'])]:
 q=opsdata.loc[keys]
 print(name,q.sep_km.min(),q.burns.to_list(),q.sum_kg220.min()*1e3,q.sum_kg220.max()*1e3)
assert len(opsdata)==17
dv=.8;mass=250*np.expm1(dv/(9.80665*220))
print('fuel per satellite in g',mass*1000,'total kg',8*mass)
print('two body orbital period h',2*np.pi*np.sqrt(9750**3/4902.800066)/3600)
sys.path.insert(0,str(s/'scripts'))
import site_geometry as sg
t=1005
d=np.load(dest/'day1.npz')
angles=np.c_[d['az'][t],d['el'][t]]
los=d['sky'][t]
elev=np.deg2rad(angles[los,1])
az=np.deg2rad(angles[los,0])
H=np.array([-np.cos(elev)*np.sin(az),-np.cos(elev)*np.cos(az),-np.sin(elev),np.ones(len(elev))]).T
def vdop(m):
    u,w,v=np.linalg.svd(m,full_matrices=False)
    print('SVD',w,'cond',w[0]/w[-1])
    return np.linalg.norm(v[:,2]/w)
v0,v3=vdop(H),vdop(np.vstack([H,sg.beacon_rows(sg.beacons3)]))
print('at 16:45',np.flatnonzero(los)+1,v0,v3)
assert los.sum()==5 and abs(v0-2271.90293)<.00005 and abs(v3-1.69150757)<1e-6
pd.DataFrame(dict(sat=np.arange(1,9),azimuth=angles[:,0],elevation=angles[:,1],visible=los)).to_csv(dest/'example.csv',index=False)
# Independently rebuild the B1 DEM horizon at the B1 site. The meteorological/ionospheric environment,
# RF lock and phase continuity are outside this geometric test.
ref=sg.beacons3[0]
lat,lon=np.radians([ref['lat'],ref['lon']])
E=np.array([-np.sin(lon),np.cos(lon),0])
U=np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
N=np.cross(U,E)
refpos=(sg.R_MOON+ref['h_km'])*U
x,y=np.meshgrid(sg.x,sg.y)
lt=-np.pi/2+2*np.arctan(np.hypot(x,y)/(2*sg.R_MOON))
ln=np.arctan2(x,y)
r=sg.R_MOON+sg.H_KM
pos=np.stack([r*np.cos(lt)*np.cos(ln),r*np.cos(lt)*np.sin(ln),r*np.sin(lt)],axis=-1)
sel=pos-refpos
h=np.hypot(sel@E,sel@N)
angle=np.degrees(np.arctan2(sel@U,h))
binref=((np.degrees(np.arctan2(sel@E,sel@N))%360)/.5).astype(int)%720
hor=np.full(720,-90.)
np.maximum.at(hor,binref[h>.05],angle[h>.05])
print('B1 distance km',np.linalg.norm(refpos-sg.USER_POS))
common=[]
for day in [1,10,19]:
    pp=np.load(dest/f'epoch{day:02d}.npz')['pos'][:1440]
    aa,ee=sg.sat_enu(pp)
    visp=ee>sg.horizon_at(aa)
    v=pp-refpos
    bins=((np.degrees(np.arctan2(v@E,v@N))%360)/.5).astype(int)%720
    visb=np.degrees(np.arctan2(v@U,np.hypot(v@E,v@N)))>hor[bins]
    co=visp&visb
    for k in [1,5,10]:
        chunks=co.reshape(-1,k,8).all(1).sum(-1)
        common.append([day,k,len(chunks),chunks.mean(),chunks.min(),(chunks>=4).sum(),(chunks>=5).sum()])
df=pd.DataFrame(common,columns='December_day window_minutes windows mean_common min_common common_ge4 common_ge5'.split())
df.to_csv(dest/'common.csv',index=False)
print(df.to_string(index=False))
print('all days',df.groupby('window_minutes')[['windows','common_ge4','common_ge5']].sum())
print('mean satellites',df[df.window_minutes==1].mean_common.mean())
print('PASS')
