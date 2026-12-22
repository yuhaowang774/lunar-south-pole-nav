"""Write the study note after pack.py has collected the verified outputs."""
from pathlib import Path
import pandas as pd,numpy as np,os
out=Path(os.environ['SIM'])/'optimization'/'joint_10y'
os.chdir(out)
def table(header,rows):
 return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']+['---:']*(len(header)-1))+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows])
def read(file):return pd.read_csv(file+'.csv')
def data(file):return read('data/'+file)
cat=read('search/catalogue')
cand=cat[(cat.days>3652.9999)&(cat.hmin>=100)]
counts=read('search/counts')
compare=read('search/compare').sort_values('Jfull')
short=read('search/shortlist')
design=read('elements')
navigation=data('navigation')
total=navigation[navigation.kind=='total']
ann=navigation[navigation.kind=='year']
def get(label,y=10):return total[(total.alias==label)&(total.year==y)].iloc[0]
def fmt(f):return (f'{f:.5f}%' if 99.99<f<100 else f'{f:.2f}%')
def ym(f):return f'{f:.3f}'
nom=get('nominal')
base=get('base')
high=get('higher')
tight=get('tight')
off=get('no_srp')
name=Path('search/winner.txt').read_text().strip()
current=compare[compare['case']==name].iloc[0]
assert current.planes==design.plane.nunique() and np.isclose(current.ge5,nom.ge5)
def metric_row(key,r):
 return [key,f'{r.hp_min:.1f}',f'{r.sep:.3f}',int(r.sat_min),fmt(r.ge5),fmt(r.sat_avail),ym(r.v50),ym(r.g50),ym(r.g95)]
def met(rows):
 return table(['工况','最低高度 km','最小间距 km','最少星数','≥5 星','纯星可解','V50','G50','G95'],[metric_row(k,r) for k,r in rows])
def put(text):return text
orbits=data('allorbits')
orbn=orbits[orbits.alias=='nominal']
orbb=orbits[orbits.alias=='base']
event=data('checks_1s')
evp=event[(event.alias=='nominal')&(event.kind=='pair')].iloc[0]
evh=event[(event.alias=='nominal')&(event.kind=='altitude')].iloc[0]
e3=[get('error'+str(i)) for i in [1,2,3]]
stress=data('stress');mc=data('mc_summary');m=mc[mc.draw>0]
mc0=mc.iloc[0]
def interval(q,prec):
 return f'{q.min():.{prec}f} 至 {q.max():.{prec}f}'
def err(t):
 return f'{sum(t)} / {len(t)}'
def searchrows():
 rows=[]
 for r in counts.itertuples():
  sub=compare[(compare.planes==r.planes)&(compare.sep>=10)&(compare.hp_min>=100)]
  if len(sub):
   sub=sub.assign(tier=np.minimum(sub.sat_min,5)).sort_values(['tier','Jfull'],ascending=[False,True])
   z=sub.iloc[0]
   vals=[int(z.sat_min),fmt(z.ge5),f'{z.sep:.2f}',ym(z.Jfull)]
  else:vals=['—']*4
  rows.append([r.planes,f'{r.sampled:,}',f'{r.spacing_pass:,}',len(sub),*vals])
 return table(['初始面数','初筛组合','间距初筛通过','分钟复核通过高度和间距','最少星数','≥5 星','间距 km','J'],rows)
nz=design.plane.nunique()
arr=' + '.join(str(k) for k in design.groupby('plane',sort=True).size())
err_ge5=[r.ge5 for r in e3]
err_sep=[r.sep for r in e3]
passed=lambda r:r.hp_min>=100 and r.sep>=10 and r.sat_min>=4 and r.v50<1.8 and r.g50<2.5
def failure(r):
 v=[]
 if r.hp_min<100:v+=['最低高度不足 100 km']
 if r.sep<10:v+=['最近间距不足 10 km']
 if r.sat_min<4:v+=['部分分钟不足四星']
 if r.v50>=1.8:v+=['VDOP 中位数超限']
 if r.g50>=2.5:v+=['GDOP 中位数超限']
 return '、'.join(v) if v else '通过本次五项工程筛选'
phase=data('phase_differences')
def phaseinfo(s):
 p=phase[(phase.alias==s)&(phase.day==3653)]
 return f'{p.delta_position_km.max():.2f}'
alt32=read('alternative/four32_performance').iloc[-1]
alt50=read('alternative/four50_performance').iloc[-1]
fourdraw=[read(f'alternative/error{j}_performance').iloc[-1] for j in range(1,4)]
weak=data('weak_geometry')
first=data('first_crossings')
def first_table():
 def val(d):return '未检出' if pd.isna(d) else f'{d:.2f}'
 rows=[]
 for v in first.itertuples():
  scheme='六面' if v.case.startswith('error/') else '四面'
  rows.append([scheme+' · '+str(int(v.case[-2:])),val(v.below4_day),int(v.below4_samples),val(v.closest_entry_day),v.entry_pair if not pd.isna(v.entry_pair) else '—',val(v.first_pass_min_km)])
 return table(['构型与样本','首次少于四星 / 天','少于四星的分钟数','首次小于 10 km / 天','首次越线星对','该次最小间距 km'],rows)
best7=compare[(compare.sat_min>=4)&(compare.planes==7)].iloc[0]
top5=compare.sort_values('ge5',ascending=False).iloc[0]
intro=f"""# 八星 ELFO 环月星座的十年联合优化与扰动验证

**本次选出 {nz} 个初始轨道面，按面编号分配 {arr} 颗卫星。** 以沙克尔顿坑底 P1 为评价点，在相同的 GRGM900C 32×32 引力和光压模型下，十年内至少可见五星的分钟占比从 {fmt(base.ge5)} 变为 {fmt(nom.ge5)}，最少可见星数从 {int(base.sat_min)} 变为 {int(nom.sat_min)}，最近星间距从 {base.sep:.2f} km 变为 {nom.sep:.2f} km。标称构型{failure(nom)}。

**验证结论**　将月球引力提高到 50×50 后，{failure(high)}。按每轴 100 m 和 0.1 m/s 的 1σ 入轨误差抽样，六面和四面构型在全部三组十年试验中都出现了可见星数不足四颗和星间距小于 10 km 的情况。建议以六面方案作为导航几何基线，以四面方案作为全顺行组网对照。现有证据不足以承诺十年免维护、严格冻结或全局最优。

本研究沿用项目 8 星、半长轴 9750 km 和坑底三信标配置。此前课程材料采用的是 [56 天方案](../README.md)，另有 [旧十年研究](../freeze_10y/README.md)。本文的“原两面”对照取后者的 e = 0.720 初值，按本次动力学重新传播。不能把三套数据拼成同一次仿真。

![十年逐年对比](overview.png)

## 1　初始轨道与可复算输入

历元为 2026-12-01 00:00:00 UTC，初始瞬时根数采用 GMAT 的 Luna / BodyInertial 坐标系。Ω 是升交点赤经，ω 是近月点幅角，M 是平近点角，TA 是由开普勒方程换算的真近点角。GMAT 输入 TA。角度单位为度，高度与距离单位为 km。初始面按相同的 i 与 Ω 分组，不要求此后始终共面。

{table(['星号','面','e','i','Ω','ω','M','TA','初始近月点高度'],[[r.sat,r.plane,f'{r.e:.3f}',f'{r.i_deg:.6f}',f'{r.RAAN_deg:g}',f'{r.AOP_deg:.6f}',f'{r.M_deg:g}',f'{r.TA_deg:.6f}',f'{r.hp0_km:.1f}'] for r in design.itertuples()])}

[高精度根数表](elements.csv) · [逐星编号和轨道诊断](design.csv) · [惯性系初始位置与速度](data/initial_states.csv) · [标称 GMAT 输入和执行日志](gmat/nominal/)

![两套星座轨道面及平近点角](layout.png)

### 组网代价与备选方案

标称方案为 7 颗顺行星和 1 颗逆行星。S7 的 i = 118.883463°，其部署与维护成本未进入评分。六面与七面方案的 J 相差仅 {best7.Jfull-current.Jfull:.5f}。若只追求五星覆盖，本次复核的最高值为 {fmt(top5.ge5)}，对应 {top5['case']}，但其间距 {top5.sep:.2f} km 和 G95 = {top5.g95:.3f} 均逊于标称方案。

考虑组网简化，另行核验全顺行的四面八星备选。其 Ω 分别为 0°、108°、252°、210°，对应两星的 M 分别为 115° 与 295°、130° 与 220°、60° 与 150°、0° 与 225°。各工况采用同一历元和相同受光参数。两种构型中有五条初始状态相同的轨迹，按标签复用同模型的传播结果。

{met([('六面 · 32×32',nom),('四面 · 32×32',alt32),('六面 · 50×50',high),('四面 · 50×50',alt50)])}

四面备选在 50×50 时{failure(alt50)}。下文对两种方案使用配对入轨误差。[四面根数](alternative/elements.csv) · [四面高阶复核](alternative/four50_performance.csv) · [四面极值复核](alternative/events.csv) · [所有入围构型根数](data/finalist_elements.csv)

## 2　任务期性能

{met([('原两面 · 十年',base)]+[(f'联合优化 · {y} 年',get('nominal',y)) for y in [1,5,10]])}

- 十年共有 {int(nom.samples):,} 个分钟样本，含首尾。标称构型少于四星共 {int(nom.below4):,} 个，少于五星共 {int(nom.below5):,} 个，连续少于五星最长 {int(nom.longest_below5)} 个样本。单年最差的五星占比为 {ann[ann.alias=='nominal'].ge5.min():.2f}%。
- 纯卫星几何可解率为 {fmt(nom.sat_avail)}，最长不可解记录为 {int(nom.max_gap_min)} 个分钟样本。纯卫星 PDOP ≤ 10 占 {fmt(nom.pdop10)}。加三座信标后几何可解率为 {fmt(nom.avail3)}，VDOP 的第 95 百分位为 {nom.v95:.3f}。V50、G50 和 G95 分别为加信标后的 VDOP 中位数、GDOP 中位数和 GDOP 第 95 百分位。
- 标称最近接近发生于约 {evp.utc_est.replace('T',' ')} UTC，星对为 {nom.pair}，局部复算为 {evp.local_km:.4f} km。最低近月点约在 {evh.utc_est.replace('T',' ')} UTC，来自 {design.loc[design.label==evh.a,'sat'].iloc[0]}，局部复算值为 {evh.local_km:.3f} km。未来时间按经过秒数换算，未预报未来闰秒。
- 原项目的几何求解程序在可见星不足 4 颗，或消去钟差后的几何矩阵行列式小于 1e−11 等情况下返回不可解标记。标称方案有 {len(weak)} 个纯星样本被标记，均正好可见四星。用奇异值分解独立检查，这些历元的纯星 GDOP 为 {weak.GDOP_svd.min():,.0f} 至 {weak.GDOP_svd.max():,.0f}，几何条件极差。[逐例诊断](data/weak_geometry.csv)
- 五项工程筛选采用最低球面高度 ≥ 100 km、星间距 ≥ 10 km、每分钟至少四星、含三信标的 V50 < 1.8 和 G50 < 2.5。至少五星作为优先目标。阈值用于本次比较，10 km 不能直接转换为碰撞概率。

[逐年和累计导航指标](data/navigation.csv) · [分段近接记录](data/approaches.csv) · [一秒步长局部复算](data/checks_1s.csv)

## 3　引力、光压和积分精度的独立对照

{met([('32×32 开光压',nom),('50×50 开光压',high),('32×32 收紧积分',tight),('32×32 关光压',off)]+[(f'入轨误差 {j}',r) for j,r in enumerate(e3,1)])}

引力、光压和积分精度三项对照均保持初始根数不变，分别修改一类设置。提高引力阶次后，十年五星占比变化 {high.ge5-nom.ge5:+.3f} 个百分点，最近间距变化 {high.sep-nom.sep:+.3f} km。关掉光压后对应变化为 {off.ge5-nom.ge5:+.3f} 个百分点和 {off.sep-nom.sep:+.3f} km。积分精度收紧后对应变化为 {tight.ge5-nom.ge5:+.3f} 个百分点和 {tight.sep-nom.sep:+.3f} km。

十年末，同编号卫星相对标称状态的最大位置差在 50×50、收紧积分、关闭光压三组分别为 {phaseinfo('higher')}、{phaseinfo('tight')}、{phaseinfo('no_srp')} km。长期相位差会改变近接时刻和星对，这一差值只反映模型或数值设置敏感性。收紧积分所得位置之差大于引力阶次对照，十年末的绝对星历精度尚未收敛。基于本次结果可以比较方案的覆盖率与间距余量，不能据此直接确定在轨避碰时刻。50×50 仍是截断模型，未作无限阶收敛证明。

[各组相位与位置差](data/phase_differences.csv) · [50×50 输入](gmat/higher/) · [积分精度对照](gmat/tight/) · [关闭光压对照](gmat/no_srp/)
"""

methods=f"""
## 4　入轨误差和相位敏感性

缺少实际入轨协方差，本次在历元的月心惯性笛卡尔系中给每颗星独立叠加零均值高斯误差，每个位置分量 1σ = 100 m，每个速度分量 1σ = 0.1 m/s。各轴、各星相互独立，随机种子 20261222。没有模拟共模发射偏差、轨道确定更新或入轨后修正。

{table(['前 56 天指标','标称','24 组范围','24 组中位数'],[[n,f'{mc0[k]:.{p}f}',interval(m[k],p),f'{m[k].median():.{max(p,1)}f}'] for n,k,p in [('最低分钟高度 km','min_height_60s',2),('最小间距 km','min_sep',3),('最少星数','minSat',0),('≥5 星占比 %','ge5',3),('纯星可解率 %','sat_avail',3),('V50','v50',3),('G50','g50',3)]])}

- 六面方案前 56 天有 {sum((m.minSat>=4)&(m.min_sep>=10))} 组同时满足每分钟至少四星和 10 km 间距筛选。取事先指定的前 3 组延长至十年。十年最小间距范围 {min(err_sep):.3f} 至 {max(err_sep):.3f} km，五星占比范围 {min(err_ge5):.2f}% 至 {max(err_ge5):.2f}%。前 56 天与十年统计存在重叠，合计仍为 24 组独立入轨样本。
- 本模型中卫星相互间没有动力学耦合。将每星 3 条完整偏差轨迹按统一时轴交叉组合，可得到 3⁸ = 6,561 个组合。{err(stress.sep_km>=10)} 个组合通过间距筛选，{err(stress.under4==0)} 个组合在所有分钟上至少可见四星，两者同时满足的有 {int(((stress.sep_km>=10)&(stress.under4==0)).sum()):,} 个。组合共享 24 条轨迹，彼此相关，只用于查找薄弱环节，不能视作 6,561 次独立蒙特卡洛试验。
- 速度偏差会改变轨道能量与相位演化。工程上应在入轨定轨后更新近接预报，优先修正半长轴和面内相位，再评估维持周期与 Δv。实际容差、可靠度及机动预算需用真实协方差、姿态和测控方案重算。

### 四面与六面的配对误差试验

在相同的三组十年入轨偏差下，比较两种构型。保持五颗共同卫星的扰动相同，四面 S1 至 S8 的误差向量依次取自六面 S1、S2、S3、S4、S5、S6、S8、S7。两组均开启光压并采用 32×32 引力。下表按误差样本交替列出。

{met([(f'{label} · 偏差 {j+1}',q[j]) for j in range(3) for label,q in [('六面',e3),('四面',fourdraw)]])}

四面备选通过五项筛选的有 {sum(passed(r) for r in fourdraw)} 组，六面方案有 {sum(passed(r) for r in e3)} 组。每个构型仅有三组十年样本，不足以对真实可靠度排序。下图和 6,561 个交叉组合仅针对六面方案。

### 多久后会出现问题

{first_table()}

时间从初始历元算起。四面样本 3 在第 {first.iloc[5].closest_entry_day:.2f} 天即进入 10 km 内，是两套构型六条误差长弧中最早的越线事件。少于四星按首个不满足条件的分钟样本计。星间距先筛查每分钟间的相对线段，对估计距离小于 15 km 的邻域用惯性系星历求极小值并反解首次进入 10 km 的时刻。表中间距仅指第一次越线事件，可能高于十年的最小间距。六面方案三组长弧中最早在第 {first.iloc[:3].below4_day.min():.2f} 天出现不足四星，最早在第 {first.iloc[:3].closest_entry_day.min():.2f} 天进入 10 km。56 天试验未覆盖这些事件。最早检出时间不构成安全轨控周期。

[首次越线时刻](data/first_crossings.csv) · [四面偏差输入](alternative/errors.csv) · [四面极值复算](alternative/events_errors.csv)

![独立入轨样本](errors.png)

[每颗星的注入误差](data/errors.csv) · [前 56 天样本](data/mc_summary.csv) · [十年重组压力测试](data/stress.csv) · [252 种星对与误差搭配](data/stress_pairs.csv)

## 5　冻结特性诊断

{table(['卫星','最低高度 km','最高近月点 km','28 日平均 e 范围','28 日平均 ω 范围（°）'],[[r.sat,f'{r.hmin:.1f}',f'{r.hmax:.1f}',f'{r.e28_low:.4f}–{r.e28_high:.4f}',f'{r.w28_low:.2f}–{r.w28_high:.2f}'] for r in orbn.itertuples()])}

八星中最大的 28 日平均偏心率峰峰值由原两面的 {orbb.delta_e.max():.4f} 变为 {orbn.delta_e.max():.4f}，近月点幅角的最大峰峰值由 {orbb.delta_w.max():.2f}° 变为 {orbn.delta_w.max():.2f}°。平滑用每小时的瞬时根数，窗口为 672 个点、每天移动一次。该统计没有进行严格的平根数变换。最低高度相对 1737.4 km 参考球面，不等于对全球山峰的最小净空。

![近月点幅角与偏心率](slow.png)

十年高度有界支持有限任务期的数值判断。[NASA 的月球冻结轨道研究](https://ntrs.nasa.gov/citations/20080041459)以平均偏心率和近月点幅角的长期漂移为重要判据。若要证明长期冻结，还需在明确的平均动力学模型中求平衡或周期解，量化慢变量的长期漂移与稳定域，并用多历元、更长时段和更完整摄动力检查工程容差。即使单星近月点稳定，多星相位与互相接近也需单独控制。

[全工况轨道极值](data/allorbits.csv) · [逐圈近月点](data/perilunes.csv) · [28 天滑动平均](data/rolling.csv)

## 6　怎样选出这组初值

1. 先用 GMAT 采样 35 天地球相对月球的轨迹，估计地球轨道面法向。用简化第三体模型的 cos² I ≈ 3(1−e²)/5 生成顺行和逆行起点，I 相对该参考面。将起点转到月心惯性系，使远月点偏向南半球。20 组节点各作 3 次 220 天、8×8 阶次预试验。用 i 增量 1.7°、ω 增量 3.3° 估计高度响应，借助受限 Powell 法修正起点。预试验只用于给出搜索种子。初始冻结条件与极区轨道设计背景见[周文艳等的研究](https://jdse.bit.edu.cn/fileSKTCXB/journal/article/sktcxb/2020/3/PDF/sktcxb-zhouwenyan.pdf)。
2. 以 20 组轨道面各 4 个独立相位为主样本，补上 24 条变体和原两面 8 条轨迹。联合改变 e、i、ω、初始轨道面数、Ω 和逐星 M。候选库 e 为 {interval(cat.ECC,3)}，i 为 {interval(cat.INC,2)}°，ω 为 {interval(cat.AOP,2)}°，含 {cat.RAAN.nunique()} 个 Ω 值和 {cat.M.nunique()} 个 M 值。轨道面和相位可不均匀。没有把同一条轨迹沿时间平移来代替另一颗星。
3. 112 条独立初值中，{int((cat.days<3652.9999).sum())} 条在十年内达到月心距终止条件，{int(((cat.days>=3652.9999)&(cat.hmin<100)).sum())} 条虽跑满十年但最低高度不足 100 km，保留 {len(cand)} 条。对 {len(cand)*(len(cand)-1)//2:,} 个星对按 10 分钟相对线段预筛，近接候选用原 GMAT 轨迹作局部插值细化。已判定不合格的星对可提前退出，初筛距离仅用于选型。
4. 在通过单星筛选的离散库内，枚举一面和两面的八星组合。三至八面使用随机生成、整面替换及逐星交换，按面数分组。主搜索种子为 20261201，共评估 {int(counts.sampled.sum()):,} 个首轮不同组合。先在 2,048 个随机时刻计算几何指标和覆盖代价，再用 48,000 个时刻算 DOP 分位数、十年五分钟网格算覆盖。局部交换单独记录，和主搜索有重叠。最终将 {len(compare)} 组构型在完整分钟网格复核。
5. 淘汰未通过高度和间距要求的构型，优先全部分钟达到五星，其次四星，再以 J 由小到大选取。对含三座信标的 DOP，J = (V95 + G95)/2 + 3 f₅ + 10 f₄ + 45 f₃ + P + 0.015 max(20 − d, 0) + 0.1 max(3 − n, 0) + 0.4 max(2 − n, 0)。fₖ 为不足 k 星的样本比例，d 为最近间距（km），n 为最少可见星数。P 为八星的 0.5 Δe₂₈ + 0.002 Δω₂₈ + 0.0007 max(180 − hmin, 0) 的平均值，Δ 表示峰峰值，角度用度，高度用 km。

{searchrows()}

表中性能列取各组已复核方案中按相同规则排序的第一名，破折号表示无通过复核的入围方案。编号 {name} 为本次选定构型，J = {current.Jfull:.5f}。初筛和交换时采用近似评分，最终按完整分钟数据重算。共面、相位和离散参数受轨迹库限制，没有穷举任意实数根数，也未纳入组网发射成本。权重由本次工程目标选取。不同权重、多历元或鲁棒性参与优化都可能得到不同方案。要主张数学全局最优，需要定义完整可行域和代价函数，再给出遍历或可核查的全局下界与最优间隙。

[轨迹库与淘汰记录](search/catalogue.csv) · [按面数统计](search/counts.csv) · [筛选阶段](search/ranking.csv) · [入围构型逐分钟复核](search/compare.csv)

## 7　动力学、几何与复算边界

- 使用 GMAT R2026a、DE405、月心动力学，地球和太阳作为点质量第三体。月球引力取 GMAT 自带 GRAIL GRGM900C 文件，标称截断至 32×32，复核至 50×50。采用 [GMAT 默认球形光压模型](https://documentation.help/GMAT/Propagator.html)，假设干质量 250 kg、有效受光面积 5 m²、Cr = 1.4、太阳辐照度 1361 W/m²。缺少实际星体参数，未加入时变姿态、反照辐射或推力。
- 自适应 RK89 标称精度设置为 1e−10，最大步长 1500 s。收紧组为 1e−11 和 900 s。每星自同一历元连续独立传播，过程无轨控和年度重置。5 年和 10 年按日历周年计 1826 和 3653 天。达到月心距 1737.4 km 或 3653 天时停止。
- 输出 Luna / BodyFixed 位置，在沙克尔顿坑底 P1（约 89.6601°S、129.1721°E）用原项目 20 m DEM、0.5° 方位分箱地平线判定卫星可见。算法以设计矩阵同时估计三维位置和接收机钟差。三信标假设持续可见、等权、同步。几何可解只代表采样点满足求解条件，未计链路中断、测距误差和设备可靠度。覆盖为一分钟采样统计，不能排除采样间隙中的短时缺星。
- 以五次样条重采样位置，利用径向速度变号定位逐圈近月点。在每个最长 35 天的分段内筛查 28 个星对的分钟相对线段，再在原始惯性系星历上局部求极小。标称、对照和误差长弧中每组最低高度及最近星间距事件，均从事件前约 37 分钟的已存状态起，用 GMAT 最大步长 1 s 局部重算。{len(event)} 个事件的两种估计最大差值为 {event.delta_m.abs().max():.3f} m。该差值用于评估局部插值，不能界定十年积分漂移。
- 另见 [站点坐标](data/site.csv)、[信标位置](data/beacons.csv)、[地形遮挡](data/horizon.csv) 和 [GMAT 文件索引](gmat/manifest.csv)。GMAT 脚本副本仅把报告文件名改为独立相对路径，原始执行日志保留运行时的路径。轨道数据和对照表均由本地运行产生。

## 8　复现步骤

从本目录运行以下命令，使用新的英文工作目录。需要本项目的 scripts 和 data 目录、GMAT R2026a 及 [Python 依赖](src/requirements.txt)。[版本与输入摘要](src/versions.txt) 记录了运行环境。默认 GMAT 程序为 D:/gmat-win-R2026a/bin/GmatConsole.exe，可用 --gmat 指定其他位置。

~~~powershell
python src/reproduce.py --mode nominal --work D:/gmat_work/replay_nominal
python src/reproduce.py --mode validate --work D:/gmat_work/replay_validate
python src/reproduce.py --mode full --work D:/gmat_work/replay_full
~~~

第一条只重跑选定的八颗星和极值复核。第二条增加高阶引力、积分精度、光压、误差和重组试验。第三条还会重建基准、轨道库、搜索和四面备选对照，局部交换同时使用存档的两次阶段性排名作为起点。三条命令独立，按需运行一条即可。结果见新目录中 solution/winner.txt 指向的目录及其 performance.csv。原始工作目录为 D:/gmat_work/joint10，逐积分步星历留在该目录以节省项目空间。
"""
Path('README.md').write_text(intro+methods,encoding='utf-8')
