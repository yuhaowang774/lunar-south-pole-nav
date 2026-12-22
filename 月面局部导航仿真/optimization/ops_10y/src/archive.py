from config import *
import shutil,hashlib,platform
from verify import name_for
dst=sim/'optimization'/'ops_10y'
def cp(src,to):
 p=dst/to
 p.parent.mkdir(exist_ok=True,parents=True)
 shutil.copy2(src,p)
def files():
 for py in 'config insertion control compact events optimize run_cases check verify hybrid budget replay archive mc_insertion extra_check hybrid_check stress_ops fallback more plots note html_view audit audit_actions'.split():
  s=Path(py+'.py')
  if s.exists():cp(s,'src/'+s.name)
 cp(ref/'solution/design.csv','inputs/solution/design.csv')
 cp(ref/'solution/errors.csv','inputs/solution/errors.csv')
 cp(ref/'navigation.csv','inputs/uncontrolled.csv')
 cp(ref/'initial_states.csv','inputs/reference_states.csv')
 for i in range(1,9):cp(f'apo{i}.npy',f'inputs/apo{i}.npy')
 for s in ['grid','hybrid_grid','insert','insert_plan','insert_rank','encounters','impulse','command_validation']:
  if Path(s+'.csv').exists():cp(s+'.csv','data/'+s+'.csv')
 import importlib.metadata as md
 deps=[m+'=='+md.version(m) for m in ['numpy','pandas','scipy','numba','matplotlib','markdown','beautifulsoup4']]
 (dst/'src/requirements.txt').write_text('\n'.join(deps)+'\n')
 inputs=[exe,exe.parents[1]/'data/gravity/luna/grgm900c.cof',sim/'scripts/site_geometry.py',sim/'scripts/optimize_elfo.py',sim/'data/dem/shackleton_20m.npy',sim/'data/dem/shackleton_20m_meta.npz']
 (dst/'src/versions.txt').write_text('Python '+platform.python_version()+'\n'+'\n'.join(deps)+'\n\nSHA256\n'+'\n'.join(hashlib.sha256(x.read_bytes()).hexdigest()+'  '+x.name for x in inputs)+'\n')
def archive():
 files()
 for s in 'comparison maneuvers sat_costs navigation events_checked propellant initial_gmat envelope avoidance schedule hybrid_schedule chosen_insertion'.split():cp(s+'.csv','data/'+s+'.csv')
 for p in ['annual','budget','avoidance']:cp(p+'.png',p+'.png')
 ep=[]
 def single(tag):
  script=Path(tag+'.script').read_text()
  log=Path(tag+'.run').read_text(errors='ignore')
  assert 'Mission run completed.' in log
  script=re.sub('ElfoReport.Filename = .*?;',"""ElfoReport.Filename = 'ops_report.txt';""",script)
  script=re.sub('Costs.Filename = .*?;',"""Costs.Filename = 'ops_burns.dv';""",script)
  assert 'D:/gmat_work' not in script
  output=dst/('gmat/'+tag+'.script')
  output.parent.mkdir(exist_ok=True,parents=True)
  output.write_text(script,encoding='ascii')
  for ext in ['run','dv']:cp(tag+'.'+ext,'gmat/'+tag+'.'+ext)
  return 'gmat/'+tag
 base=pd.read_csv('cases.csv')
 base['inner']=base.cycle
 base['cap']=np.where(base.guard>0,9,0)
 addon=pd.DataFrame([dict(case=key,insertion='cheap',cycle=56,inner=28,band=4,guard=20,extra=0,cap=6,draw=d,degree=deg,tight=False) for key,d,deg in [('hybrid1',1,32),('hybrid2',2,32),('hybrid3',3,32),('hybrid50',1,50),('stress','1 / S5=23 S8=9',32),('fallback','1 / S5=23 S8=9 / S5 period=28',32)]])
 save(pd.concat([base,addon]),dst/'data/cases.csv')
 costs=pd.read_csv('comparison.csv')
 encl=[]
 for case in costs.case:
  encl.append(pd.read_csv(case+'/close.csv'))
  for i in range(1,9):
   tag=name_for(case,i);path=single(tag)
   ep.append(dict(case=case,sat=i,raw=tag,script=path+'.script',console=path+'.run',dv=path+'.dv'))
 save(ep,dst/'gmat/manifest.csv')
 save(pd.concat(encl,ignore_index=True),dst/'data/close.csv')
 for p in Path('local').glob('*.script'):
  cp(p,'gmat/local/'+p.name)
  cp(p.with_suffix('.run'),'gmat/local/'+p.stem+'.run')
  target=dst/'gmat/local'/p.name
  target.write_text(re.sub('ElfoReport.Filename = .*?;',f"""ElfoReport.Filename = 'local_{p.stem}.txt';""",target.read_text()),encoding='ascii')
 for d in range(4,25):
  for i in range(1,9):single(f'init_mc/d{d:02d}/s{i}')
 print(dst,len(ep),'satellite mappings')
if __name__=='__main__':
 if 'src' in sys.argv:files()
 else:archive()

