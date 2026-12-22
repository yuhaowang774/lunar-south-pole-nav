"""Run archived GMAT inputs from an empty ASCII path, then recompute performance and costs for one scenario."""
import shutil,sys,os,subprocess,csv,argparse,re
from pathlib import Path
def main():
 src=Path(__file__).resolve().parent
 base=src.parent
 cases=list(csv.DictReader((base/'gmat'/'manifest.csv').open(encoding='utf-8-sig')))
 parser=argparse.ArgumentParser()
 parser.add_argument('--case',choices=sorted({r['case'] for r in cases}),default='hybrid1')
 parser.add_argument('--gmat',type=Path,default=Path(os.getenv('GMAT_CONSOLE','D:/gmat-win-R2026a/bin/GmatConsole.exe')))
 parser.add_argument('--work',type=Path,required=True)
 parser.add_argument('--jobs',type=int,default=4)
 a=parser.parse_args()
 work=a.work.resolve()
 sim=Path(os.getenv('SIM',str(base.parents[1]))).resolve()
 if not (sim/'scripts/site_geometry.py').exists():parser.error('Set SIM to the simulation directory, with scripts/ and data/')
 if not str(work).isascii() or (work.exists() and any(work.iterdir())):parser.error('Provide an empty ASCII-only path, to avoid overwriting results')
 if not a.gmat.is_file():parser.error('Specify --gmat pointing to GmatConsole.exe')
 if a.jobs<1:parser.error('--jobs must be positive')
 work.mkdir(exist_ok=True,parents=True)
 for s in ['config','events','check','verify']:shutil.copy2(src/(s+'.py'),work/(s+'.py'))
 ref=base/'inputs'
 os.environ.update(ELFO_REF=str(ref),SIM=str(sim),GMAT_CONSOLE=str(a.gmat.resolve()),PYTHONUTF8='1',ELFO_WORK=str(work/'geom'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 sys.path.insert(0,str(work))
 from config import run,pool
 from check import evaluate,tag
 from verify import check
 def job(r):
  t=tag(a.case,int(r['sat']))
  s=(base/r['script']).read_text(encoding='ascii')
  s=s.replace('ops_report.txt',(work/(t+'.txt')).as_posix()).replace('ops_burns.dv',(work/(t+'.dv')).as_posix())
  run(t,s)
 pool(job,[r for r in cases if r['case']==a.case],min(a.jobs,1 if a.case=='plain' else 8))
 (work/a.case).mkdir(exist_ok=True)
 evaluate(a.case)
 check(a.case)
 import pandas as pd,numpy as np
 q=pd.read_csv(work/a.case/'metrics.csv').iloc[-1]
 v=pd.read_csv(base/'data/comparison.csv').set_index('case').loc[a.case]
 for field in ['min_alt_km','sep_km','sat_min','ge5','dv_mean','dv_max','burns']:
  print(field,'run',q[field],'archive',v[field],'difference',q[field]-v[field])
if __name__=='__main__':main()

