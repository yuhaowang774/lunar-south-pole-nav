"""Run from the archive's src folder, e.g. python reproduce.py --mode nominal --work D:/gmat_work/elfo_replay."""
import argparse,os,sys,shutil,subprocess
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description='ELFO GMAT replay in a new, ASCII-only work folder')
 p.add_argument('--work',type=Path,required=True)
 p.add_argument('--mode',choices=['nominal','validate','full'],default='nominal')
 p.add_argument('--gmat',type=Path,default=Path(os.getenv('GMAT_CONSOLE','D:/gmat-win-R2026a/bin/GmatConsole.exe')))
 p.add_argument('--jobs',type=int,default=8)
 opts=p.parse_args()
 src=Path(__file__).resolve().parent
 archive=src.parent
 project=Path(os.getenv('SIM',archive.parents[1])).resolve()
 dest=opts.work.resolve()
 if not str(dest).isascii():p.error('please provide an ASCII-only work path for GMAT')
 if dest.exists() and any(dest.iterdir()):p.error('choose an empty work directory so results are not overwritten')
 if not (project/'scripts'/'site_geometry.py').is_file():p.error('SIM must point to the simulation directory containing scripts/site_geometry.py')
 if not opts.gmat.exists():p.error('set --gmat to GmatConsole.exe')
 if opts.jobs<1:p.error('--jobs must be positive')
 dest.mkdir(exist_ok=True,parents=True)
 for s in list(src.glob('*.py'))+[src/'template.txt']:shutil.copy2(s,dest/s.name)
 env=os.environ.copy()
 env.update(SIM=str(project),GMAT_CONSOLE=str(opts.gmat.resolve()),ELFO_WORK=str(dest/'geom'),PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 def call(*args):subprocess.run([sys.executable,'-u',*args],cwd=dest,env=env,check=True)
 def copy(name,to=None):
  out=dest/(to or name)
  out.parent.mkdir(parents=True,exist_ok=True)
  shutil.copy2(archive/name,out)
 if opts.mode=='full':
  call('frames.py')
  call('base.py')
  call('analyse.py')
  call('verify_events.py','base')
  call('probe.py')
  call('bank.py','0','20',str(opts.jobs))
  call('extra.py')
  call('catalogue.py')
  for old in ['scout','prelim']:copy(f'search/{old}_ranking.csv',f'{old}/ranking.csv')
  call('search.py','solution','20','1000')
  call('improve.py','solution')
  call('finalists.py','solution')
 else:
  copy('design.csv','solution/design.csv')
  for i in range(1,9):copy(f'gmat/nominal/S{i}.script',f'seed/s{i}.script')
  call('replay_nominal.py',str(opts.jobs))
 if opts.mode!='nominal':
  call('validate.py','all',str(opts.jobs))
  call('verify_events.py','winner','higher','no_srp','tight','error/d01','error/d02','error/d03')
  call('stress.py')
  if opts.mode=='full':
   call('geometry_audit.py')
   call('alternative.py')
   call('four_error.py')
   call('violations.py')
   call('layout.py')
   call('diagnostics.py')
   call('plots.py')
 else:call('verify_events.py','winner')
 print('Replay results:',dest)
if __name__=='__main__':main()

