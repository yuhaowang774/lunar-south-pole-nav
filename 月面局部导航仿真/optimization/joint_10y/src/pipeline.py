from common import *
import csv
def ready(n):
 if not Path('catalogue.csv').exists():return False
 df=list(csv.DictReader(open('catalogue.csv')))
 if len(df)!=112:return False
 ok=[v for v in df if v['hmin'] and float(v['hmin'])>=100 and float(v['days'])>3652.9999]
 nd=sum(bool(v['hmin']) for v in df)
 count=sum(1 for _ in open('links.csv'))-1
 return nd>=n and count==len(ok)*(len(ok)-1)//2
def launch(cmd):
 print(time.ctime(),cmd,flush=True)
 task=cmd.split(' ')[0].split('.')[0]
 log=Path('pipeline_'+task+'.out')
 with log.open('wb') as f:
  r=subprocess.run([sys.executable,'-u']+cmd.split(),stdout=f,stderr=subprocess.STDOUT)
 if r.returncode!=0:raise ValueError(log.read_text()[-1400:])
def pipeline():
 while not ready(50):time.sleep(12)
 if not Path('prelim/exchanges.csv').exists():
  launch('search.py prelim 8 450')
  launch('improve.py prelim')
 while not ready(112):time.sleep(12)
 if not Path('solution/exchanges.csv').exists():
  launch('search.py solution 20 1000')
  launch('improve.py solution')
 if not Path('solution/winner.txt').exists():launch('finalists.py solution')
 launch('validate.py all 12')
 launch('verify_events.py winner higher error/d01 error/d02 error/d03 no_srp tight')
 print(time.ctime(),'complete',flush=True)
if __name__=='__main__':pipeline()
