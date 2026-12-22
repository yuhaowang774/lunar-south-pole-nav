"""Render the Markdown study with relative links to the verified local files."""
import os,markdown,bs4,pandas as pd
from pathlib import Path
out=Path(os.environ['SIM'])/'optimization'/'joint_10y'
s=bs4.BeautifulSoup(markdown.markdown((out/'README.md').read_text(encoding='utf-8'),extensions=['tables','fenced_code']),'html.parser')
nav=[]
for i,h in enumerate(s.select('h2'),1):
 h['id']='s'+str(i)
 label=['初始轨道与构型','任务期性能','模型敏感性','入轨偏差试验','冻结特性','优化与选型','动力学与几何','复算方法'][i-1]
 nav.append(f'<a href="#s{i}"><small>0{i}</small> {label}</a>')
for tag in s.find_all('table'):tag.wrap(s.new_tag('div',attrs={'class':'wide'}))
for a in s.find_all('a'):
 if not a.get('href','').startswith('http'):
  assert (out/a['href']).exists(),a
for im in s.select('img'):
 assert (out/im['src']).is_file()
 im.wrap(s.new_tag('a',href=im['src'],attrs={'class':'picture','title':'查看原图'}))
s.select('p')[1]['class']='note'
title=s.h1.get_text()
s.h1.decompose()
df=pd.read_csv(out/'data/navigation.csv')
r=df[(df.alias=='nominal')&(df.kind=='total')&(df.year==10)].iloc[0]
cards=''.join([f'<div><span>{k}</span><b>{v}</b></div>' for k,v in [('十年五星覆盖率',f'{r.ge5:.2f}%'),('最低近月点高度',f'{r.hp_min:.2f} km'),('最近星间距',f'{r.sep:.2f} km'),('三信标 VDOP 中位数',f'{r.v50:.3f}')]])
style="""
*{box-sizing:border-box}body{margin:0;color:#1a364b;background:#f3f7fa;font:16px/1.86 "Microsoft YaHei","PingFang SC",sans-serif}a{color:#086d74;text-underline-offset:4px}a:hover{color:#a44925}
main{max-width:1450px;margin:auto;display:grid;grid-template-columns:220px minmax(0,1fr);gap:26px;padding:27px}
aside{position:sticky;top:30px;align-self:start;font-size:15px}aside strong{font-size:21px;letter-spacing:1px;display:block;margin:0 9px 18px;color:#10304b}aside a{display:block;text-decoration:none;padding:8px 12px;color:#25455a;border-radius:5px}aside a:hover{background:white}small{color:#207e7b;margin-right:10px;letter-spacing:1px}aside hr{border:none;border-top:1px solid #c5d6df;margin:20px 0}
article{background:#fff;box-shadow:0 4px 45px #1547700c;border-radius:12px;overflow:hidden}header{background:#10364e;padding:40px 5.3% 38px;color:white;border-top:6px solid #158780}
.kicker{font-size:14px;letter-spacing:2px;color:#afe3df;font-weight:bold}h1{font-size:clamp(25px,2.45vw,36px);line-height:1.42;margin:12px 0 26px}
.bar{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;border-top:1px solid #406274;padding-top:20px}.bar span{color:#d1e6ed;font-size:13px}.bar b{display:block;font-size:clamp(20px,1.95vw,27px);line-height:1.55;font-variant-numeric:tabular-nums}
section{padding:18px 5.3% 56px}.note{padding:14px 19px;border-left:4px solid #bd5b31;background:#fff6ee;color:#603019}.note strong{color:#983c19}
h2{color:#113a53;font-size:25px;margin:52px 0 12px;padding-top:23px;border-top:1px solid #cbdbe4;line-height:1.45}h3{font-size:20px;color:#125963;margin:32px 0 10px}
img{display:block;width:100%;height:auto}.picture{display:block;margin:28px 0 16px}.wide,pre{overflow-x:auto;margin:19px 0}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;font-size:14px;white-space:nowrap}td,th{padding:8px 11px;border-bottom:1px solid #dae5e9;text-align:right}th{color:white;background:#22536a;font-weight:500}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#f1f7f8}tr:hover td{background:#e0f3f1}li{margin:10px 0}ul,ol{padding-left:22px}pre{background:#eff5f8;color:#173c56;padding:15px;font-size:13px}
@media(max-width:980px){main{display:block;padding:8px}aside{position:static;display:flex;overflow:auto;white-space:nowrap;gap:3px}aside hr,aside strong{display:none}aside a{font-size:14px}.bar{grid-template-columns:1fr 1fr}header{padding:25px 5%}section{padding:12px 5%}h2{font-size:21px}body{font-size:15px}}@media print{aside{display:none}main{display:block;padding:0}article{box-shadow:none}h2,h3{break-after:avoid}img,table{break-inside:avoid}body{font-size:11pt}table{font-size:8pt}td,th{padding:4px}header,th{color:black;background:white}.kicker,.bar span{color:#226879}.wide,pre{overflow:visible}pre{white-space:pre-wrap}}
"""
html=f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{style}</style></head><body><main><aside><strong>ELFO　/　08</strong><a href="#home">研究结论</a>{''.join(nav)}<hr><a href="elements.csv">逐星根数表 ↗</a><a href="search/compare.csv">入围构型对照 ↗</a><a href="gmat/manifest.csv">GMAT 文件索引 ↗</a></aside>
<article id="home"><header><div class="kicker">沙克尔顿坑底 P1　 /　 GMAT 十年仿真　 /　 六面标称方案</div><h1>{title}</h1><div class="bar">{cards}</div></header><section>{str(s)}</section></article></main></body></html>"""
(out/'index.html').write_text(html,encoding='utf-8')
print('links',len(s.find_all('a')),'tables',len(s.find_all('table')),'illustrations',len(s.find_all('img')))

