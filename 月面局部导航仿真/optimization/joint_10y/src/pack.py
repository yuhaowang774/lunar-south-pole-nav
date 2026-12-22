"""Assemble a lightweight study archive, without the large per-integration-step ephemerides."""
from diagnostics import *
import shutil,hashlib,platform
import scipy,matplotlib,numba
outdir=SIM/'optimization'/'joint_10y'
def copy(src,out=None):
 dst=outdir/(out or src)
 dst.parent.mkdir(exist_ok=True,parents=True)
 shutil.copy2(src,dst)
def source():
 for s in ('common base frames probe bank extra util analyse catalogue search improve finalists validate verify_events stress diagnostics geometry_audit alternative four_error violations layout pipeline replay_nominal reproduce plots pack report').split():
  if Path(s+'.py').exists():copy(s+'.py','src/'+s+'.py')
 copy('template.txt','src/template.txt')
 info=[f'{mod.__name__}=={mod.__version__}' for mod in [np,pd,scipy,numba,matplotlib]]
 (outdir/'src/requirements.txt').write_text('\n'.join(info)+'\n')
 def digest(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
 items={p:SIM/p for p in ['scripts/optimize_elfo.py','scripts/site_geometry.py','scripts/gmat_bank.py','scripts/gen_elfo_gmat.py','data/dem/shackleton_20m.npy','data/dem/shackleton_20m_meta.npz']}
 for p in ['bin/GmatConsole.exe','data/gravity/luna/grgm900c.cof','data/planetary_ephem/spk/DE405AllPlanets.bsp','data/time/tai-utc.dat']:items[p]=GMAT.parents[1]/p
 (outdir/'src/versions.txt').write_text('Python '+platform.python_version()+'\n'+'\n'.join(info)+'\nSHA-256\n'+'\n'.join(digest(v)+'  '+k for k,v in items.items()),encoding='utf-8')
def collect():
 source()
 for s in ['first_crossings','finalist_elements','weak_geometry','checks_1s','navigation','approaches','phase_differences','initial_states','stress_pairs','stress','mc_summary','allorbits','perilunes','rolling','beacons','site','horizon']:
  copy(s+'.csv','data/'+s+'.csv')
 for s in ['layout','overview','slow','errors']:copy(s+'.png')
 for p in ['catalogue.csv','probes.csv','links.csv','extra.csv']:copy(p,'search/'+p)
 for p in ['counts','shortlist','ranking','compare','exchanges','best','first_stage']:
  copy('solution/'+p+'.csv','search/'+p+'.csv')
 for s in ['prelim','scout']:copy(s+'/ranking.csv','search/'+s+'_ranking.csv')
 copy('solution/winner.txt','search/winner.txt')
 copy('solution/errors.csv','data/errors.csv')
 copy('solution/design.csv','design.csv')
 design=pd.read_csv('solution/design.csv')
 sat=[]
 for j,row in design.iterrows():
  body=Path(row.label+'.script').read_text()
  e,i,w,O,v,a=[float(re.search('NavSat\\.'+key+' = ([^;]+);',body).group(1)) for key in ['ECC','INC','AOP','RAAN','TA','SMA']]
  assert abs(v-row.TA)<1.e-7 and abs(TA(e,row.M)-row.TA)<1.e-7
  sat.append([row.sat,row.label,a,e,i,O,w,row.M,v,round(a*(1-e)-1737.4,5)])
 df=pd.DataFrame(sat,columns=['sat','label','a_km','e','i_deg','RAAN_deg','AOP_deg','M_deg','TA_deg','hp0_km'])
 df.insert(1,'plane',pd.factorize(pd.MultiIndex.from_frame(df[['i_deg','RAAN_deg']]),sort=False)[0]+1)
 df.to_csv(outdir/'elements.csv',index=False,encoding='utf-8-sig')
 manifest=[]
 def one(tag,alias,sat):
  name=f'gmat/{alias}/{sat}'
  s=Path(tag+'.script').read_text()
  log=Path(tag+'.run').read_text(errors='ignore')
  assert 'Mission run completed.' in log
  dest=outdir/(name+'.script')
  dest.parent.mkdir(parents=True,exist_ok=True)
  txt='joint_'+alias.replace('/','_')+'_'+sat+'.txt'
  mod=re.sub(r"ElfoReport.Filename = .*?;",f"ElfoReport.Filename = '{txt}';",s)
  dest.write_text(mod,encoding='ascii')
  copy(tag+'.run',name+'.run')
  manifest.append([tag,name+'.script',name+'.run',txt])
 for alias,folder in groups().items():
  for i,tag in enumerate(pd.read_csv(folder+'/orbits.csv').tag):one(tag,alias,f'S{i+1}')
 altcase=pd.read_csv('alt_design.csv').nominal_case.iloc[0]
 copy('alt_design.csv','alternative/elements.csv')
 copy('events_alt.csv','alternative/events.csv')
 for kind,folder in [('four32',altcase),('four50','alt')]:
  for f in ['performance','close','orbits']:copy(folder+'/'+f+'.csv','alternative/'+kind+'_'+f+'.csv')
  for i,tag in enumerate(pd.read_csv(folder+'/orbits.csv').tag):one(tag,kind,f'S{i+1}')
 copy('alt_errors.csv','alternative/errors.csv')
 copy('events_alt_error-d01.csv','alternative/events_errors.csv')
 extra_cases=[]
 for j in range(1,4):
  folder=f'alt_error/d{j:02d}'
  extra_cases.append(folder)
  for f in ['performance','close','orbits']:copy(folder+'/'+f+'.csv',f'alternative/error{j}_'+f+'.csv')
  for i,tag in enumerate(pd.read_csv(folder+'/orbits.csv').tag):one(tag,f'four_error{j}',f'S{i+1}')
 for j in range(4,25):
  for i in range(1,9):one(f'mc/d{j:02d}/s{i}',f'mc/d{j:02d}',f'S{i}')
 for p in Path('local').glob('*.script'):
  tag=p.with_suffix('').as_posix()
  if p.stem.startswith(tuple(g.replace('/','-')+'_' for g in [*groups().values(),'alt',altcase,*extra_cases])):one(tag,'events',p.stem)
 pd.DataFrame(manifest,columns=['raw_tag','script','log','new_report_name']).to_csv(outdir/'gmat/manifest.csv',index=False,encoding='utf-8-sig')
 for alias in ['nominal','higher','tight','no_srp']:
  for j in range(1,9):
   a=(outdir/f'gmat/{alias}/S{j}.script').read_text()
   assert 'GRGM900C.COF' in a.upper()
   assert ('SRP = On;' in a)==(alias!='no_srp')
   assert ('Degree = 50;' in a)==(alias=='higher')
   assert ('Accuracy = 1e-11;' in a)==(alias=='tight')
 print('archive:',outdir,len(manifest),'scripts')
if __name__=='__main__':
 if 'source' in sys.argv:source()
 else:collect()

