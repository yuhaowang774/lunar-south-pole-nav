from archive import dst
from config import *
import bs4,markdown,json
s=bs4.BeautifulSoup(markdown.markdown((dst/'README.md').read_text(encoding='utf8'),extensions=['tables','fenced_code']),'html.parser')
nav=[]
for i,h in enumerate(s.select('h2'),1):
 h['id']='s'+str(i)
 label=['控制时序','十年表现','避碰效果','燃料预算','误差验证','联合优化','数据与复算'][i-1]
 nav.append(f'<a href="#s{i}"><span>0{i}</span>{label}</a>')
for tag in s.select('table'):tag.wrap(s.new_tag('div',attrs={'class':'wide'}))
for link in s.select('a'):
 if not link.get('href','').startswith('http'):assert (dst/link['href']).exists(),link
for im in s.select('img'):
 assert (dst/im['src']).is_file()
 im.wrap(s.new_tag('a',href=im['src'],attrs={'class':'picture','title':'打开原图'}))
s.select('p')[1]['class']='note'
title=s.h1.get_text();s.h1.decompose()
df=pd.read_csv('comparison.csv').set_index('case')
h=df.loc[['hybrid1','hybrid2','hybrid3']]
q=pd.read_csv('propellant.csv').query("scheme=='hybrid' and isp==220 and margin==0.3").iloc[0]
cards=''.join([f'<div><span>{k}</span><b>{v}</b></div>' for k,v in [('三组最低星间距',f'{h.sep_km.min():.2f} km'),('三组最低五星占比',f'{h.ge5.min():.2f}%'),('统一额度 · 每星',f'{q.common_mps:.1f} m/s'),('八星推进剂预算',f'{q.common_fleet_kg:.3f} kg')]])
e=pd.read_csv('envelope.csv')
items={j:list(z.sort_values('sat').envelope) for j,z in e.groupby('scheme')}
widget="""<div id="tool"><h3>调整推进剂预算</h3><p>改变比冲和余量可重新换算推进剂。选择策略会切换仿真 Δv 数据，图表和正文保留原始设置。</p>
<div class="params">
<label>维持策略<select id="scheme"><option value="hybrid">56 / 28 圈变周期</option><option value="economy">固定 56 圈</option><option value="guard">固定 28 圈并错相</option></select></label>
<label>有效比冲 <output id="ispText">220 s</output><input id="isp" type="range" min="100" max="400" step="5" value="220"></label>
<label>规划余量 <output id="marginText">30%</output><input id="margin" type="range" min="0" max="100" step="5" value="30"></label></div>
<div class="bar results" aria-live="polite"><div><span>每星统一额度</span><b id="dv"></b></div><div><span>每星统一配给</span><b id="g"></b></div><div><span>八星统一配给</span><b id="kg"></b></div><div><span>按星差异化合计</span><b id="separate"></b></div></div>
<button type="button" id="reset">恢复参考设置</button><span class="quiet">固定干质量 250 kg，未模拟推力器变化对闭环的影响。</span></div>"""
s.select('#s4')[0].insert_after(bs4.BeautifulSoup(widget,'html.parser'))
style="""
*{box-sizing:border-box}html{scroll-padding:22px}body{margin:0;color:#19344c;background:#f1f6f8;font:16px/1.88 "Microsoft YaHei","PingFang SC",sans-serif}a{color:#026d6d;text-underline-offset:4px}a:hover{color:#a44925}
main{max-width:1470px;margin:auto;display:grid;grid-template-columns:204px minmax(0,1fr);gap:25px;padding:26px}
aside{position:sticky;top:32px;align-self:start;font-size:15px}aside strong{font-size:22px;letter-spacing:1px;display:block;margin:0 9px 18px;color:#10304b}aside a{display:block;text-decoration:none;padding:8px 12px;color:#234b60;border-radius:5px}aside a:hover{background:white}aside span{color:#117d7c;margin-right:12px;letter-spacing:1px}aside hr{border:none;border-top:1px solid #c5d6df;margin:20px 0}
article{background:#fff;box-shadow:0 4px 45px #1547700c;border-radius:10px;overflow:hidden}header{background:#10364e;padding:38px 5% 34px;color:white;border-top:6px solid #178b81}
.kicker{font-size:14px;letter-spacing:2px;color:#b0e3df;font-weight:bold}h1{font-size:clamp(24px,2.55vw,37px);line-height:1.42;margin:12px 0 26px}
.bar{display:grid;grid-template-columns:repeat(4,1fr);gap:13px;border-top:1px solid #45677a;padding-top:18px}.bar span{color:#d1e6ed;font-size:13px}.bar b{display:block;font-size:clamp(18px,1.94vw,27px);line-height:1.55;font-variant-numeric:tabular-nums}
section{padding:18px 5% 56px}.note{padding:14px 19px;border-left:4px solid #178b81;background:#edf8f6;color:#103f43}.note strong{color:#005d59}
h2{color:#113a53;font-size:25px;margin:46px 0 12px;padding-top:23px;border-top:1px solid #cbdbe4;line-height:1.45}h3{font-size:20px;color:#125963;margin:32px 0 10px}
img{display:block;width:100%;height:auto}.picture{display:block;margin:28px 0 16px}.wide,pre{overflow-x:auto;margin:19px 0}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;font-size:14px;white-space:nowrap}td,th{padding:8px 10px;border-bottom:1px solid #dae5e9;text-align:right}th{color:white;background:#22536a;font-weight:500}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#f1f7f8}tr:hover td{background:#e0f3f1}li{margin:10px 0}ul,ol{padding-left:22px}pre{background:#eff5f8;color:#173c56;padding:15px;font-size:13px}
.wide:first-of-type table{white-space:normal}.wide:first-of-type td,.wide:first-of-type th{text-align:left;vertical-align:top}.wide:first-of-type td:first-child{width:110px;font-weight:bold}.wide:first-of-type td:nth-child(2){width:35%}
#tool{padding:20px 24px;margin:22px 0;background:#f1f8f7;border-radius:10px;border:1px solid #cae3e2;font-size:14.5px}#tool h3{margin:0}#tool p{margin:6px 0 15px}.params{display:grid;grid-template-columns:repeat(3,1fr);gap:24px}.params output{color:#03776f;float:right;font-weight:bold}.params input,.params select{display:block;width:100%;margin:8px 0;accent-color:#04776f;min-height:32px}.params select,button{background:#fff;border:1px solid #a4c9c7;border-radius:5px;color:#184f54;padding:6px;font-size:14px;cursor:pointer}.results{border-top:1px solid #b5d6d2;margin:12px 0 18px}.results b{color:#00665d}.results span,.quiet{color:#406277}.quiet{font-size:13px;margin-left:12px}
@media(max-width:980px){main{display:block;padding:8px}aside{position:static;display:flex;overflow:auto;white-space:nowrap;gap:3px}aside hr,aside strong{display:none}aside a{font-size:14px}.bar{grid-template-columns:1fr 1fr}header{padding:25px 5%}section{padding:12px 5%}h2{font-size:21px}body{font-size:15px}.params{grid-template-columns:1fr;gap:6px}.quiet{display:block;margin:8px 0}.wide:first-of-type table{min-width:660px}}@media print{aside{display:none}main{display:block;padding:0}article{box-shadow:none}h2,h3{break-after:avoid}img,table,#tool{break-inside:avoid}body{font-size:11pt}table{font-size:8pt}td,th{padding:4px}header,th{color:black;background:white}.kicker,.bar span{color:#226879}.wide,pre{overflow:visible}pre{white-space:pre-wrap}}
"""
logic="""
const get=id=>document.getElementById(id)
function recalc(){
 let I=+get('isp').value,m=+get('margin').value
 let x=costs[get('scheme').value].map(d=>d*(1+m/100))
 let v=Math.ceil(Math.max(...x)*10)/10,f=u=>250*Math.expm1(u/(I*9.80665))
 get('ispText').textContent=I+' s'
 get('marginText').textContent=m+'%'
 get('dv').textContent=v.toFixed(1)+' m/s'
 get('g').textContent=(1000*f(v)).toFixed(1)+' g'
 get('kg').textContent=(8*f(v)).toFixed(3)+' kg'
 get('separate').textContent=x.reduce((a,u)=>a+f(u),0).toFixed(3)+' kg'
}
for(let id of ['scheme','isp','margin'])get(id).addEventListener('input',recalc)
get('reset').onclick=()=>{get('isp').value=220;get('margin').value=30;get('scheme').value='hybrid';recalc()}
recalc()
"""
html=f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{style}</style></head><body><main><aside><strong>ELFO　/　08</strong><a href="#home">选型建议</a>{''.join(nav)}<hr><a href="data/comparison.csv">工况对照 ↗</a><a href="data/propellant.csv">推进剂预算 ↗</a><a href="gmat/manifest.csv">GMAT 索引 ↗</a></aside>
<article id="home"><header><div class="kicker">沙克尔顿坑底 P1　 /　 GMAT 十年闭环仿真　 /　 56 与 28 圈变周期策略</div><h1>{title}</h1><div class="bar">{cards}</div></header><section>{str(s)}</section></article></main>
<script>const costs={json.dumps(items)};
{logic}</script></body></html>"""
(dst/'index.html').write_text(html,encoding='utf-8')

