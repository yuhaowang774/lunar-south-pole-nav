from archive import dst
from config import *
from playwright.sync_api import sync_playwright
def validate():
 b=pd.read_csv(dst/'data/maneuvers.csv')
 s=pd.read_csv(dst/'data/comparison.csv').set_index('case')
 cross=pd.read_csv(dst/'data/events_checked.csv')
 manifest=pd.read_csv(dst/'gmat/manifest.csv')
 assert len(manifest)==len(s)*8 and len(s)==17
 assert len(cross)==len(s)*2 and abs(cross.err_m).max()<10
 assert np.all(s.samples==5260321)
 assert len(pd.read_csv(dst/'data/initial_gmat.csv'))==192
 assert len(pd.read_csv(dst/'data/grid.csv'))==800 and len(pd.read_csv(dst/'data/hybrid_grid.csv'))==108
 for f in (dst/'src').glob('*.py'):compile(f.read_text(encoding='utf-8-sig'),str(f),'exec')
 for f in (dst/'gmat').rglob('*.script'):
  assert 'Mission run completed.' in f.with_suffix('.run').read_text(errors='ignore')
  assert "D:/gmat_work" not in f.read_text()
 for c in s.index:
  dv=[];k=0
  for q in manifest[manifest.case==c].itertuples():
   path=dst/q.script
   raw=Path(q.raw+'.script').read_text()
   replace=lambda f:re.sub(r"(ElfoReport|Costs).Filename = '[^']+';",'FILE;',f)
   assert replace(raw)==replace(path.read_text())
   r=np.loadtxt(dst/q.dv)
   assert np.isclose(r[0,0],3600) and abs(r[:,0]-(r[:,1]-31375.500428638676)*D).max()<.1
   values=norm(r[:,3:6])*1000
   v=b[(b.case==c)&(b.sat==q.sat)].dv_mps.to_numpy()
   assert np.max(np.abs(v-values))<1.e-9
   dv.append(values.sum());k+=sum(values>0)
  assert k==s.loc[c,'burns'] and abs(max(dv)-s.loc[c,'dv_max'])<1e-8
  assert abs(sum(dv)-s.loc[c,'sum_dv'])<1e-8
  assert abs((250*np.expm1(np.array(dv)/(220*9.80665))).sum()-s.loc[c,'sum_kg220'])<1e-8
 for link in re.findall(r'\]\(([^)]+)\)',(dst/'README.md').read_text(encoding='utf8')):
  if not link.startswith('http'):assert (dst/link).exists(),link
 p=pd.read_csv(dst/'data/propellant.csv')
 with sync_playwright() as pl:
  browser=pl.chromium.launch(headless=True)
  page=browser.new_page(viewport={'width':1330,'height':910},device_scale_factor=.8)
  page.goto((dst/'index.html').as_uri())
  assert page.evaluate('[...document.images].every(x=>x.complete && x.naturalWidth>100)')
  assert page.evaluate('[...document.querySelectorAll("a[href^=\'#\']")].every(a=>document.querySelector(a.hash))')
  page.screenshot(path='report_preview.png')
  page.locator('aside a[href="#s4"]').click()
  page.screenshot(path='widget_preview.png')
  for v in p.itertuples():
   page.locator('#scheme').select_option(v.scheme)
   for id,x in [('margin',v.margin*100),('isp',v.isp)]:
    page.locator('#'+id).evaluate("(e,val)=>{e.value=val;e.dispatchEvent(new Event('input'))}",x)
   assert page.locator('#kg').inner_text()==f'{v.common_fleet_kg:.3f} kg'
   assert page.locator('#separate').inner_text()==f'{v.sum_kg:.3f} kg'
  page.locator('#reset').click()
  assert page.locator('#scheme').input_value()=='hybrid'
  for width in [390,1280]:
   page.set_viewport_size({'width':width,'height':850})
   assert page.evaluate('document.body.scrollWidth<=innerWidth')
  browser.close()
 print('Validated all 17 cases and 27 calculator combinations, 192 insertion maneuvers, both strategy grids, local links and charts, 2 viewports.')
 print('Max local event residual m',abs(cross.err_m).max())
 print('Scripts:',len(list((dst/'gmat').rglob('*.script'))),'Files:',len(list(x for x in dst.rglob('*') if x.is_file())))
if __name__=='__main__':validate()

