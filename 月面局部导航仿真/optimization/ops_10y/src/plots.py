from config import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a8bdc8','axes.labelcolor':'#435569','xtick.color':'#465b6e','ytick.color':'#465b6e','axes.titlecolor':'#122f48','axes.titleweight':'bold','axes.titlepad':12,'axes.titlelocation':'left','axes.grid':True,'axes.grid.axis':'y','grid.color':'#e0eaed','axes.axisbelow':True,'text.color':'#14364b'})
ink='#0f3449';teal='#007d76';blue='#3d62a5';amber='#c7761d';red='#b74431';grey='#78899d';purple='#7660a8'
def head(fig,title,sub):
 fig.text(.066,.934,title,fontsize=20.5,weight='bold',color=ink)
 fig.text(.066,.879,sub,fontsize=11.5,color='#46637a')
def finish(f,s,note):
 f.text(.067,.029,note,fontsize=10,color='#40596a')
 f.savefig(s+'.png',dpi=175)
 f.savefig(s+'_preview.png',dpi=80)
 plt.close(f)
def annual():
 df=pd.read_csv('navigation.csv').query("kind=='annual'")
 old=pd.read_csv(ref/'navigation.csv').query("kind=='year'")
 f,axes=plt.subplots(2,2,figsize=(14,8.6))
 head(f,'相位维持与避碰对十年运行的影响','六面八星   /   32×32 月球引力及太阳光压   /   相同三组入轨偏差。每条曲线取三组中当年表现最差的数值。')
 f.subplots_adjust(top=.729,bottom=.122,left=.081,right=.965,hspace=.39,wspace=.18)
 for ids,label,c,marker,ls in [(['error1','error2','error3'],'无轨控',grey,'s','-'),(['economy','econ2','econ3'],'固定 56 圈',amber,'^','-'),(['guard1','guard2','guard3'],'固定 28 圈并避碰',blue,'x','--'),(['hybrid1','hybrid2','hybrid3'],'56 / 28 圈变周期',teal,'o','-')]:
  q=old[old.alias.isin(ids)].rename(columns={'sep':'sep_km','hp_min':'min_alt_km'}) if c==grey else df[df.case.isin(ids)]
  assert len(q)==30
  for ax,key,title in zip(axes.flat,['sep_km','ge5','sat_min','min_alt_km'],['最近星间距（km）','P1 至少五星可见的分钟占比（%）','P1 每分钟最少可见卫星数','最低近月点高度（km）']):
   line=q.groupby('year')[key].min()
   ax.plot(line.index,line.values,marker=marker,ls=ls,color=c,lw=2 if c==teal else 1.45,ms=6 if c!=teal else 4.5,label=label)
   ax.set_xticks(range(1,11));ax.set_xlim(.65,10.35)
   ax.set_title(title,fontsize=13)
   if key=='sat_min':ax.set_ylim(1.75,5.25);ax.set_yticks([2,3,4,5])
   if key=='ge5':ax.set_ylim(top=101)
 for ax,y in [(axes[0,0],10)]:ax.axhline(y,ls=':',lw=1.5,color=red)
 for ax in axes[1]:ax.set_xlabel('任务年')
 h,l=axes[0,0].get_legend_handles_labels()
 f.legend([*h,Line2D([0],[0],ls=':',color=red)],[*l,'10 km 筛选线'],ncol=5,loc='center left',bbox_to_anchor=(.052,.821),frameon=False)
 finish(f,'annual','年度窗口共用边界分钟。曲线重叠表示多个方案表现接近。高度相对 1737.4 km 参考球面，星间距经局部极值搜索。')
def budget():
 b=pd.read_csv('envelope.csv').query("scheme=='hybrid'").sort_values('sat')
 p=pd.read_csv('propellant.csv').query("scheme=='hybrid' and margin==0.3 and isp==220").iloc[0]
 df=pd.read_csv('maneuvers.csv');x=df[df.case=='hybrid1']
 f,(a,z)=plt.subplots(1,2,figsize=(14,7.2))
 head(f,'八颗卫星的推进剂预算如何分配','左图为各星不同工况下的最大分项之和与 30% 余量，右图为第 1 组误差样本的累计消耗。两图均采用 56 / 28 圈策略。')
 f.subplots_adjust(left=.075,right=.958,top=.72,bottom=.182,wspace=.205)
 k=np.arange(1,9)
 a.bar(k,b.max_insert,.68,color=blue,label='入轨双脉冲')
 a.bar(k,b.max_post,.68,bottom=b.max_insert,color=teal,label='后续维持及避碰')
 a.bar(k,b.envelope*.30,.68,bottom=b.envelope,color='#c4d7d9',label='规划余量')
 a.axhline(p.common_mps,ls='--',color=red,lw=1.5,label='统一装载额度')
 a.set_ylim(0,p.common_mps*1.17)
 for i,v in zip(k,b.with30):a.text(i,v+(.045 if v>p.common_mps-.04 else .014),f'{v:.2f}',fontsize=9,ha='center')
 a.set_title('按卫星分解的十年 Δv（m/s）',fontsize=13);a.set_xticks(k,['S'+str(i) for i in k]);a.set_xlim(.4,8.6)
 h,l=a.get_legend_handles_labels()
 f.legend(h,l,loc='center left',bbox_to_anchor=(.054,.811),frameon=False,ncol=4,fontsize=10.5)
 cs=[teal,ink,blue,purple,amber,'#bc6696','#507827',red]
 for i in k:
  q=x[x.sat==i].sort_values('day')
  z.step(np.r_[0,q.day/365.3,10],np.r_[0,q.dv_mps.cumsum(),q.dv_mps.sum()],where='post',color=cs[i-1],lw=1.8,label=f'S{i}')
 z.set_title('样本 1 的逐星累计 Δv（m/s）',fontsize=13)
 z.set_xlim(-.15,10.2);z.set_xticks(np.arange(0,11,2));z.set_xlabel('任务年');z.set_ylim(bottom=0)
 z.legend(loc='upper left',frameon=False,ncol=4,fontsize=9)
 z.set_ylim(top=z.get_ylim()[1]*1.19)
 finish(f,'budget','以单星干质量 250 kg、比冲 220 s 估算。入轨后的第一天包括两次修正。额度未包含月球捕获、姿态控制、失效恢复或离轨。')
def avoidance():
 b=pd.read_csv('avoidance.csv').sort_values('day')
 f,ax=plt.subplots(figsize=(13.8,6.8))
 head(f,'三次预报近接事件的实际间距','同一组初始偏差下，比较纯相位维持与主动错相。每组柱对应同一个星对和同一场近接事件。')
 f.subplots_adjust(left=.09,bottom=.19,top=.718,right=.963)
 x=np.arange(3)
 for j,(key,n,c) in enumerate([('economy','固定 56 圈',grey),('hybrid1','56 / 28 圈变周期',teal),('noavoid','固定 28 圈',amber),('guard1','固定 28 圈并避碰',blue)]):
  xx=x+(j-1.5)*.184
  ax.bar(xx,b[key],.166,label=n,color=c)
  for u,v in zip(xx,b[key]):ax.text(u,v+.32,f'{v:.2f}',ha='center',fontsize=10.2,color=ink)
 ax.set_xticks(x,[f'S{r.sat1}–S{r.sat2}  ·  第 {r.day:.1f} 天' for r in b.itertuples()])
 ax.set_ylim(0,np.nanmax(b[['economy','hybrid1','noavoid','guard1']].to_numpy())*1.16)
 ax.set_ylabel('最近距离（km）')
 ax.axhline(10,color=red,ls=':',lw=1.4,label='10 km 筛选线')
 ax.legend(ncol=5,loc='upper center',bbox_to_anchor=(.5,1.25),frameon=False,fontsize=10.7)
 finish(f,'avoidance','事件由无误差参考星历中小于 20 km 的近接记录选出。不同策略的全局最近星对可能改变，表中距离仅对应这三次事件。')
if __name__=='__main__':annual();budget();avoidance()


