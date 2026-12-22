"""Schematic initial mean anomalies and orbital planes. All elements come from the computed finalists."""
from plots import *
def render():
 fig=plt.figure(figsize=(14.1,9.35))
 head(fig,'八星 ELFO 星座的轨道面与初始相位','月心惯性系   /   2026 年 12 月 1 日 00:00 UTC   /   半长轴 9,750 km   /   右图按初始平近点角 M 排列')
 d0=pd.read_csv('solution/design.csv')
 da=pd.read_csv('alt_design.csv')
 for k,(d,top,bottom,title) in enumerate([(d0,.771,.429,'六面方案     ·     七颗顺行，一颗逆行'),(da,.294,.066,'四面备选     ·     全部顺行，每面两颗')]):
  groups=list(d.groupby(['INC','RAAN'],sort=False))
  n=len(groups)
  fig.text(.065,top+.071,title,color=ink,fontsize=14,weight='bold')
  ax=fig.add_axes([.455,bottom,.492,top-bottom])
  ax.set_xlim(-5,365);ax.set_ylim(.5,n+.5)
  ax.spines[:].set_visible(False)
  ax.set_yticks([])
  ax.xaxis.tick_top()
  ax.tick_params(axis='x',length=0,pad=7,labelsize=10.5)
  ax.set_xticks(np.arange(0,361,45),[f'{t}°' for t in range(0,361,45)])
  ax.grid(axis='x',color='#c9d9df',linestyle=':',lw=1)
  xx=[.081,.158,.23,.311,.393]
  for x,field in zip(xx,['轨道面','Ω','e','i','ω']):
   fig.text(x,top+.018,field,fontsize=11,ha='center',color='#536c7e',weight='bold')
  for m,((i,o),g) in enumerate(groups):
   y=n-m;fy=bottom+(y-.5)*(top-bottom)/n
   c=teal if k==0 else '#3365a1'
   if i>90:c=red
   ax.hlines(y,0,360,color='#d5e2e7',lw=1.5,zorder=1)
   for col,(x,v) in enumerate(zip(xx,[f'{m+1:02d}',f'{o:.0f}°',f'{g.ECC.iloc[0]:.3f}',f'{i:.2f}°',f'{g.AOP.iloc[0]:.2f}°'])):
    fig.text(x,fy,v,fontsize=11,ha='center',va='center',color=c if col==0 or i>90 else ink,weight='bold' if col==0 else 'normal')
   for s in g.itertuples():
    ax.scatter(s.M,y,marker='D' if i>90 else 'o',color=c,s=93,edgecolor='white',lw=1.5,zorder=3)
    right=s.M>300
    ax.annotate(f'{s.sat}  {s.M:g}°',(s.M,y),xytext=(-9 if right else 9,0),textcoords='offset points',va='center',ha='right' if right else 'left',fontsize=10.5,weight='bold',color=c,bbox={'fc':'white','ec':'none','pad':.9})
 fig.text(.065,.022,'Ω 为升交点赤经，e 为偏心率，i 为倾角，ω 为近月点幅角。图中 M 只表示相位，星座在空间的实际距离需由星历计算。',color='#516b7e',fontsize=10.5)
 export(fig,'layout')
if __name__=='__main__':render()

