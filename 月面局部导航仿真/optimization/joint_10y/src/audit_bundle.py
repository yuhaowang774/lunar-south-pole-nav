from pathlib import Path
import csv,re,os,sys
from playwright.sync_api import sync_playwright
o=Path(os.environ['SIM'])/'optimization'/'joint_10y'
def csvread(f):return list(csv.DictReader((o/f).open(encoding='utf-8-sig')))
for f in o.glob('src/*.py'):compile(f.read_text(encoding='utf-8-sig'),f,'exec')
manifest=csvread('gmat/manifest.csv')
for r in manifest:
 assert (o/r['script']).exists()
 assert 'Mission run completed.' in (o/r['log']).read_text(errors='ignore')
 origin=Path(r['raw_tag']+'.script').read_text()
 replace=lambda x: re.sub('ElfoReport.Filename = .*?;','__report__',x)
 assert replace(origin)==replace((o/r['script']).read_text())
assert len({r['new_report_name'] for r in manifest})==len(manifest)
assert len(csvread('search/catalogue.csv'))==112
assert len(csvread('search/compare.csv'))==11
assert len(csvread('data/first_crossings.csv'))==6
assert len(csvread('data/checks_1s.csv'))==16
assert len(csvread('data/stress.csv'))==6561
assert len(csvread('data/errors.csv'))==24*8
assert len(csvread('data/mc_summary.csv'))==25
assert len(csvread('data/navigation.csv'))==104
assert len(csvread('data/finalist_elements.csv'))==8*11
with sync_playwright() as p:
 b=p.chromium.launch(headless=True)
 page=b.new_page(viewport={'width':1310,'height':865},device_scale_factor=.8)
 page.goto((o/'index.html').as_uri())
 for w in [1310,390]:
  page.set_viewport_size({'width':w,'height':865})
  assert page.evaluate('document.body.scrollWidth<=innerWidth')
  assert page.evaluate('[...document.images].every(x=>x.complete&&x.naturalWidth>50)')
  assert page.evaluate('[...document.querySelectorAll("a[href^=\'#\']")].every(a=>document.querySelector(a.hash))')
  if w>1000:page.screenshot(path='web_preview.png')
 b.close()
print('OK',len(manifest),'archived scripts with logs, geometry, stress, links, desktop and mobile')

