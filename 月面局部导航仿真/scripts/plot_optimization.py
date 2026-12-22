"""Replot the search and the 56-day check from exported tables only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

OUT=Path(__file__).resolve().parents[1]/'optimization'
spec=json.loads((OUT/'selected.json').read_text())
df=pd.read_csv(OUT/'comparison.csv')
d=pd.read_csv(OUT/'daily.csv')
sel=df[(df.ecc==spec['ecc']) & (df.layout==json.dumps(spec['layout']))].iloc[0]
ink='#102c44'; muted='#53697B'; teal='#047e78'; gold='#b05b18'; grid='#dbe4ea'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei'],'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':grid,'axes.titlelocation':'left','axes.titlecolor':ink,
                     'axes.titleweight':'bold','text.color':ink,'xtick.color':muted,'ytick.color':muted,
                     'axes.labelcolor':muted,'font.size':10})
fig,axs=plt.subplots(2,2,figsize=(14,8.2))
fig.subplots_adjust(left=.075,right=.96,top=.795,bottom=.13,hspace=.57,wspace=.24)
fig.text(.075,.918,'沙克尔顿坑底  /  8 星布局与 56 天连续传播结果',size=21,weight='bold')
fig.text(.075,.863,f"推荐方案     {int(sel.planes)} 个轨道面     ·     偏心率 {sel.ecc:.3f}     ·     最少可见 {int(sel.fewest)} 星     ·     最低球面高度 {sel.minHeight:.1f} km     ·     3 座坑缘信标",color=teal,size=12)
ax=axs[0,0]
ax.set_title('各面数通过筛选的最低综合指标   /   越低越好',pad=11)
for e,c,m,dx in [(.8,gold,'o',-.06),(.772,teal,'s',.06)]:
    a=df[(df.ecc==e)&df.valid].groupby('planes').worstScore.min()
    ax.scatter(a.index+dx,a,s=53,c=c,marker=m,label=f'e = {e:.3f}',zorder=4)
ax.set(xticks=range(1,9),xlim=(.5,8.5),xlabel='初始轨道面数量')
ax.margins(y=.26)
ax.legend(ncol=2,loc='best',frameon=False,fontsize=9)
ax=axs[0,1]
ax.set_title('推荐方案的初始升交点赤经与平近点角',pad=11)
for i,(r,m) in enumerate(spec['layout'],1):
    ax.scatter(m,r,s=54,c=teal,zorder=3)
    ax.annotate(f'S{i}',(m,r),xytext=(0,8),ha='center',textcoords='offset points',fontsize=9)
ax.set(xticks=range(0,361,45),yticks=range(0,361,60),xlim=(-14,374),ylim=(-18,385),xlabel='平近点角 M (°)',ylabel='RAAN (°)')
ax=axs[1,0]
ax.set_title('每天的最低球面高度   /   km',pad=11)
ax.plot(d.day,d.minHeight,color=teal,lw=2)
ax.axhline(50,color=gold,lw=1.3,ls='--')
ax.text(1,58,'50 km 筛选线',color=gold,va='bottom',size=9)
ax.set_ylim(0,max(d.minHeight)*1.13)
ax=axs[1,1]
ax.set_title('每天的定位几何   /   8 星与 3 信标，95 分位数',pad=11)
for label,col,c in [('GDOP','G95',ink),('VDOP','V95',teal)]:
    ax.plot(d.day,d[col],label=label,color=c,lw=2)
ax.margins(y=.28)
ax.legend(ncol=2,frameon=False,loc='best')
for ax in axs[1]:
    ax.set(xticks=[1,7,14,21,28,35,42,49,56],xlim=(1,56),xlabel='自 2026-12-01 00:00 UTC 起的天数')
    ax.axvspan(28.5,56,color='#edf4f6',zorder=-2)
for ax in axs.flat:
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=grid,alpha=.8,lw=.8)
fig.text(.075,.031,'综合指标取两段 28 天内 GDOP 与 VDOP 的 95 分位数均值中较大者。左上图空缺表示该组没有通过复核的入围方案。下排阴影表示后 28 天。',color=muted,size=10)
fig.savefig(OUT/'overview.png',dpi=170)
fig.savefig(OUT/'preview.png',dpi=82)
