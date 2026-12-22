import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from pathlib import Path
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'font.size':11,'xtick.color':'#405565','ytick.color':'#405565','axes.edgecolor':'#b1c2ca','text.color':'#132c40','axes.labelcolor':'#33485b',
 'axes.spines.right':False,'axes.spines.top':False,'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlepad':12,'axes.titlecolor':'#113453',
 'axes.facecolor':'#ffffff','figure.facecolor':'#ffffff','axes.axisbelow':True,'axes.grid':True,'axes.grid.axis':'y','grid.color':'#e2e9ec','grid.linewidth':.85})
ink='#0d3555';teal='#037c79';red='#bc522e';violet='#7058a7'
def head(f,t,b):
 f.text(.065,.944,t,fontsize=21,weight='bold',color=ink)
 f.text(.065,.898,b,fontsize=11.5,color='#47647b')
def export(f,key):
 f.savefig(f'{key}.png',dpi=180,facecolor='white')
 f.savefig(f'{key}_preview.png',dpi=81,facecolor='white')
 plt.close(f)
def overview():
 df=pd.read_csv('navigation.csv').query("kind=='year'")
 fig,axes=plt.subplots(2,2,figsize=(13.8,8.7))
 head(fig,'八星 ELFO 方案的逐年表现','2026 年 12 月 1 日起传播十年，卫星全程无轨控。坑底 P1 每分钟评估一次，星间距与近月点高度另作极值搜索。')
 fig.subplots_adjust(left=.074,bottom=.115,right=.973,top=.761,hspace=.42,wspace=.18)
 for ax,(key,title,threshold) in zip(axes.flat,[('ge5','P1 至少可见五颗卫星的时间占比（%）',None),('sep','全星座最近星间距（km）',10.),('v50','P1 加三座信标后的 VDOP 中位数',1.8),('hp_min','全星座最低近月点高度（km）',100.)]):
  for alias,name,c,marker,ls in [('base','原两面方案 · 32×32', '#778491','s','-'),('nominal','联合优化 · 32×32',teal,'o','-'),('higher','联合优化 · 50×50',violet,'x','--')]:
   q=df[df.alias==alias]
   ax.plot(q.year,q[key],label=name,marker=marker,color=c,ls=ls,lw=2 if alias!='higher' else 1.3,ms=6,markeredgewidth=1.3)
  ax.set_title(title,fontsize=13)
  ax.set_xticks(range(1,11))
  ax.set_xlim(.65,10.35)
  ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
  if key=='ge5':ax.set_ylim(top=101)
  if threshold:
   ax.axhline(threshold,lw=1.35,ls=':',color=red)
   lo,hi=ax.get_ylim()
   ax.set_ylim(min(lo,threshold-(hi-lo)*.05),max(hi,threshold+(hi-lo)*.05))
 for ax in axes[1]:ax.set_xlabel('任务年')
 handles,labels=axes[0,0].get_legend_handles_labels()
 handles.append(Line2D([0],[0],color=red,lw=1.6,ls=':'))
 labels.append('工程筛选线或目标值')
 fig.legend(handles,labels,ncol=4,loc='center left',bbox_to_anchor=(.052,.846),frameon=False,fontsize=11)
 fig.text(.067,.026,'三组均开启太阳光压。原两面方案取 e = 0.720 的十年对照组。两条优化曲线重叠处表示两种引力阶次的结果接近。',color='#456078',fontsize=10)
 export(fig,'overview')
def slow():
 df=pd.read_csv('rolling.csv')
 fig,axes=plt.subplots(2,2,figsize=(13.8,8.7),sharey='row')
 head(fig,'偏心率与近月点幅角的长期变化','每小时估算瞬时根数，取连续 28 天的滑动平均。横轴表示窗口起点距初始历元的年数。')
 fig.subplots_adjust(left=.079,bottom=.117,right=.975,top=.754,hspace=.32,wspace=.086)
 cs=['#007d7c','#c6532b','#704f9f','#2359a2','#a4810e','#be5785','#526567','#589236']
 for col,alias in enumerate(['base','nominal']):
  for row,field in enumerate(['e28','w28']):
   ax=axes[row,col]
   for i in range(1,9):
    q=df[(df.alias==alias)&(df.sat==i)]
    ax.plot(q.start_day/365.25,q[field],color=cs[i-1],lw=1,alpha=.92,label=f'S{i}')
   ax.set_xlim(0,10);ax.set_xticks(range(11))
   if row==0:ax.set_title(['原两面方案','联合优化方案'][col],fontsize=14)
   if col==0:ax.set_ylabel(['偏心率 e','近月点幅角 ω（°）'][row])
   if row==1:ax.set_xlabel('经过年数')
 h,l=axes[0,0].get_legend_handles_labels()
 fig.legend(h,l,ncol=8,loc='center left',bbox_to_anchor=(.055,.842),frameon=False,fontsize=11)
 fig.text(.065,.026,'两组同用 GRGM900C 32×32 和太阳光压。组内编号对应各自初始构型。曲线重合时，部分卫星会被遮挡。',fontsize=10,color='#456078')
 export(fig,'slow')
def errors():
 df=pd.read_csv('mc_summary.csv')
 x=df[df.draw>0];p=df.iloc[0]
 fig,axes=plt.subplots(2,2,figsize=(13.8,8.7))
 head(fig,'入轨误差对星间距和坑底覆盖的影响','月心惯性系各轴独立加噪，位置 1σ = 100 m，速度 1σ = 0.1 m/s。前 3 组延长至十年，其余 21 组传播 56 天。')
 fig.subplots_adjust(left=.078,bottom=.135,right=.973,top=.789,hspace=.55,wspace=.2)
 for ax,key,title in [(axes[0,0],'min_sep','前 56 天最近星间距（km）'),(axes[0,1],'ge5','前 56 天至少五星可见占比（%）')]:
  ax.axhline(p[key],color=teal,lw=1.7,ls='--')
  ax.scatter(x.draw,x[key],c=[violet if i<=3 else '#356796' for i in x.draw],s=32,zorder=4)
  ax.set_xticks([1,3,6,9,12,15,18,21,24]);ax.set_xlabel('独立入轨样本编号');ax.set_title(title,fontsize=13)
  ax.ticklabel_format(style='plain',axis='y',useOffset=False)
  if key=='min_sep':ax.axhline(10,color=red,lw=1.3,ls=':')
 q=pd.read_csv('navigation.csv').query("kind=='year'")
 for ax,key,title in [(axes[1,0],'sep','各任务年最近星间距（km）'),(axes[1,1],'ge5','各任务年至少五星可见占比（%）')]:
  for i,(alias,c,name) in enumerate([('nominal',teal,'标称'),('error1',violet,'样本 1'),('error2','#1662a1','样本 2'),('error3','#c4810a','样本 3')]):
   b=q[q.alias==alias]
   ax.plot(b.year,b[key],label=name,ls='--' if i==0 else '-',color=c,marker='o' if i else None,ms=4,lw=1.7)
  if key=='sep':ax.axhline(10,color=red,lw=1.3,ls=':')
  ax.set_xticks(range(1,11));ax.set_xlabel('任务年');ax.set_title(title,fontsize=13)
 h,l=axes[1,0].get_legend_handles_labels()
 fig.legend(h+[Line2D([0],[0],color=red,ls=':')],l+['10 km 筛选线'],loc='lower center',bbox_to_anchor=(.5,.004),ncol=5,frameon=False)
 fig.text(.065,.842,'上排每个点对应一次八星独立抽样，紫色点为延长传播的三组。下排比较这三组与标称方案。',fontsize=10.5,color='#456078')
 export(fig,'errors')
if __name__=='__main__':overview();slow();errors()

