"""Project figures based on GMAT first day, continuous run and termination event."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.interpolate import CubicSpline
from site_geometry import az_centers,horizon,sat_enu,horizon_at,beacons3
root=Path(__file__).resolve().parents[1];O=root/'optimization'; F=root/'figures'
W=Path('D:/gmat_work/course56')
ink='#112e43';mut='#496174';teal='#087d79';amber='#b36a0e';red='#ac3932'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#aec0c9','text.color':ink,'xtick.color':mut,'ytick.color':mut,'axes.labelcolor':mut,'font.size':12,'axes.titleweight':'bold','axes.titlecolor':ink,'axes.axisbelow':True,'grid.color':'#dce5eb','grid.linewidth':.8})
def save(fig,name):
 fig.savefig(F/name,dpi=195,facecolor='white')
 plt.close(fig)
x0=np.loadtxt(root/'data/elfo8_moonfixed_60s_ep1.txt',skiprows=1)[0,1:].reshape(8,3)
az,el=sat_enu(x0)
fig,ax=plt.subplots(figsize=(11,5.18))
fig.subplots_adjust(left=.08,right=.97,bottom=.16,top=.82)
ax.set_title('坑底用户看到的卫星与坑缘信标',loc='left',fontsize=18,pad=29)
ax.text(0,1.035,'2026-12-01 00:00 UTC     阴影表示各方位的地形遮挡范围',transform=ax.transAxes,color=mut)
ax.fill_between(az_centers,0,horizon,color='#c6d2d8');ax.plot(az_centers,horizon,color='#687e8a')
for i,(a,b) in enumerate(zip(az,el)):
 if b<=horizon_at(a):continue
 c=teal if i<5 else amber
 ax.scatter(a,b,s=94,c=c,zorder=3)
 ax.annotate('S'+str(i+1),(a,b),xytext=(0,10),textcoords='offset points',ha='center',color=c,weight='bold')
for i,b in enumerate(beacons3):
 ax.scatter(b['az'],b['el'],color=red,s=105,marker='^',zorder=4)
 ax.annotate('B'+str(i+1),(b['az'],b['el']),xytext=(0,-23),textcoords='offset points',ha='center',color=red,weight='bold')
ax.set(xticks=range(0,361,45),xlim=(0,360),ylim=(0,79),xlabel='方位角 (°)',ylabel='仰角 (°)')
ax.grid(axis='y')
print('sky',az,el)
save(fig,'fig6_mechanism.png')
spec=pd.read_csv(O/'elements.csv')
fig,ax=plt.subplots(figsize=(7.5,7.62))
fig.subplots_adjust(left=.12,right=.95,bottom=.19,top=.86)
ax.set_title('8 颗卫星的初始平近点角',fontsize=19,loc='left',pad=23)
ax.text(0,1.015,'轨道面 A   Ω = 0°                  轨道面 B   Ω = 210°',transform=ax.transAxes,fontsize=13,color=mut)
for i,t in enumerate(spec.itertuples()):
 c=teal if i<5 else amber
 ax.hlines(7-i,0,t.M_deg,color=c,lw=3)
 ax.scatter(t.M_deg,7-i,s=100,c=c)
 ax.annotate(f'{t.M_deg}°',(t.M_deg,7-i),xytext=(12,0),textcoords='offset points',va='center',fontsize=14,color=c,weight='bold')
ax.set(xlim=(-6,365),ylim=(-.6,7.6),xticks=range(0,361,45),yticks=range(8),yticklabels=list(reversed(spec.satellite)),xlabel='平近点角 M (°)')
ax.axhline(2.5,color='#c5cdd4',ls='--');ax.grid(axis='x');ax.tick_params(length=0,pad=7)
fig.text(.115,.055,'A 面布置 5 星，B 面布置 3 星。两面均采用非等间隔相位。',fontsize=13,color=mut)
save(fig,'fig_elfo_2d_panel.png')
checks=[]
for name,step in [('boundary',300),('boundary60',60)]:
 x=np.loadtxt(W/(name+'.txt'),skiprows=1);times=x[:,0]/86400; h=np.linalg.norm(x[:,1:].reshape(-1,8,3),axis=2)-1737.4
 assert abs(h[-1,7])<.01 and times[-1]>72
 t50=CubicSpline(times,h[:,7]-50).roots(extrapolate=False)[0]
 checks.append([step,t50,times[-1],h[-1,7],*x[-1,22:25]])
 print(checks[-1])
pd.DataFrame(checks,columns=['maxstep_s','S8_50km_day','S8_radius_day','S8_height_km','X_km','Y_km','Z_km']).to_csv(O/'boundary_check.csv',index=False)
daily=pd.read_csv(O/'daily.csv')
fig,axs=plt.subplots(1,2,figsize=(13,5.2))
fig.subplots_adjust(left=.065,right=.977,top=.85,bottom=.16,wspace=.25)
a,b=axs
for i in range(8):
 idx=find_peaks(-h[:,i])[0]
 t=times[idx]; y=h[idx,i]
 if i==7:t=np.append(t,times[-1]);y=np.append(y,h[-1,7])
 a.plot(t,y,color=red if i==7 else '#95a9b6',lw=2.3 if i==7 else 1.1,alpha=1 if i==7 else .85)
a.axvline(56,color=ink,ls='--');a.axhline(50,color=amber,ls=':')
a.set(xticks=[0,14,28,42,56,72],xlim=(0,74),ylim=(-22,860),ylabel='近月点球面高度 (km)')
a.text(54,783,'56 天',ha='right')
a.scatter(times[-1],0,s=36,c=red,zorder=4)
a.text(70,102,'S8 第 72.09 天触及参考球面',color=red,ha='right',fontsize=11,bbox=dict(facecolor='white',alpha=.92,edgecolor='none'))
a.set_title('无轨控延长传播下的近月点变化',loc='left',fontsize=15,pad=14)
b.plot(daily.day,daily.G95,color=ink,lw=2.4,label='GDOP')
b.plot(daily.day,daily.V95,color=teal,lw=2.4,label='VDOP')
b.set(xticks=[1,7,14,21,28,35,42,49,56],xlim=(1,56),ylim=(1.35,2.43),ylabel='每日第 95 百分位数')
b.legend(ncol=2,loc='upper right',frameon=False);b.set_title('56 天内的坑底几何表现（8 星与 3 信标）',loc='left',fontsize=15,pad=14)
for a in axs:a.grid(axis='y');a.set_xlabel('自起始历元起的天数')
save(fig,'stability56.png')
fig,ax=plt.subplots(figsize=(10,7.2));fig.subplots_adjust(left=.1,right=.97,bottom=.13,top=.85)
t=np.arange(1441)/60
for f,l,c in [('仅8星','仅 8 星',ink),('8星+3信标','8 星加 3 信标',teal),('8星+6信标','8 星加 6 信标',amber)]:
 v=pd.read_csv(root/'results'/('timeseries_坑底真实DEM_'+f+'.csv')).vdop.values[:1441]
 ax.plot(t,v,lw=2.2,c=c,label=f'{l}（中位数 {np.median(v):.2f}）')
ax.set(xlim=(0,24),xticks=range(0,25,3),ylim=(0,None),xlabel='时间 (h)',ylabel='VDOP')
ax.set_ylim(0,ax.get_ylim()[1]*1.14)
ax.set_title('首日 24 小时垂直定位几何',fontsize=20,pad=24)
ax.grid();ax.legend(loc='upper right',frameon=False,fontsize=12)
save(fig,'fig8_series.png')
fig,ax=plt.subplots(figsize=(8,4.5))
fig.subplots_adjust(left=.15,right=.95,bottom=.22,top=.82)
idx=find_peaks(-h[:,7])[0]
tt=np.append(times[idx],times[-1]);hh=np.append(h[idx,7],h[-1,7])
ax.axvspan(56,73,color='#f9eae3')
ax.plot(tt,hh,color=teal,lw=3)
ax.axhline(50,color=amber,ls='--')
ax.axvline(56,color=mut,ls=':')
ax.scatter(72.09,0,c=red,s=65,zorder=5)
ax.set(xlim=(0,74),ylim=(-25,max(hh)*1.15),xticks=[0,14,28,42,56,72],xlabel='自 2026-12-01 起的天数',ylabel='高度 (km)')
ax.set_title('S8 无轨控近月点高度',fontsize=20,pad=10)
ax.grid(axis='y')
ax.text(55,max(hh)*1.02,'56 天评价期结束',ha='right',fontsize=14)
ax.text(71,110,'72.09 天',ha='right',color=red,weight='bold',fontsize=15)
save(fig,'s8_lifetime.png')
