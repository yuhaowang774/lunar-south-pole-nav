from archive import dst
from config import *
def read(file):return pd.read_csv(file+'.csv')
def table(top,q):
 return '\n'.join(['| '+' | '.join(top)+' |','|'+'|'.join(['---']+['---:']*(len(top)-1))+'|']+['| '+' | '.join(map(str,r))+' |' for r in q])
def rng(x,n=2):return f'{min(x):.{n}f}–{max(x):.{n}f}'
c=read('comparison').set_index('case')
e=read('envelope')
p=read('propellant')
z=read('sat_costs')
n=read('navigation')
m=read('maneuvers')
mc=read('initial_gmat')
tca=read('avoidance').sort_values('day')
names={'plain':'比较基线','noavoid':'28 圈，不错相','guard1':'28 圈，主动错相','economy':'56 圈，不错相','hybrid1':'56 / 28 圈'}
groups={'固定 56 圈':['economy','econ2','econ3'],'固定 28 圈并错相':['guard1','guard2','guard3'],'变周期 56 / 28 圈':['hybrid1','hybrid2','hybrid3']}
h=c.loc[groups['变周期 56 / 28 圈']]
c0=c.loc[groups['固定 56 圈']]
g=c.loc[groups['固定 28 圈并错相']]
hc=c.loc['hybrid50']
fly=c.loc['hybrid1']
sig=c.loc['guard1']
dv=e[e.scheme=='hybrid']
ex=p.query('scheme=="hybrid" and margin==0.30 and isp==220').iloc[0]
budget=p.query('margin==0.30 and isp==220').set_index('scheme')
a=read('events_checked')
cmdcheck=read('command_validation')
old=pd.read_csv(ref/'navigation.csv')
baseline=old[old.alias.isin(['error1','error2','error3'])&(old.kind=='total')&(old.year==10)]
sel=read('hybrid_grid').iloc[0]
plan=read('chosen_insertion')
eff=read('grid')
assert ((h.sat_min>=4)&(h.sep_km>=10)&(h.min_alt_km>=100)&(h.v50<1.8)&(h.g50<2.5)).all()
def result_rows():
 return table(['策略','最近距离 km','五星占比','总点火数','平均 Δv','最大 Δv','八星耗量 g'],[[label,f'{v.sep_km:.2f}',f'{v.ge5:.4f}%',int(v.burns),f'{v.dv_mean:.3f}',f'{v.dv_max:.3f}',f'{v.sum_kg220*1000:.1f}'] for k,label in names.items() for v in [c.loc[k]]])
def samples():
 return table(['策略','最差间距 km','各组点火数','平均 Δv 范围','三组单星最大 Δv','八星耗量范围 g'],[[key,f'{sub.sep_km.min():.2f}',' / '.join(map(str,sub.burns.astype(int))),rng(sub.dv_mean,3),f'{sub.dv_max.max():.3f}',rng(sub.sum_kg220*1000,1)] for key,k in groups.items() for sub in [c.loc[k]]])
def tests():
 ids=['hybrid1','hybrid2','hybrid3','hybrid50','higher','tighter']
 return table(['工况','最低高度 km','最近距离 km','最近星对','最少星数','五星占比','最大 Δv'],[[label,f'{b.min_alt_km:.2f}',f'{b.sep_km:.3f}',b.pair,int(b.sat_min),f'{b.ge5:.4f}%',f'{b.dv_max:.3f}'] for label,i in zip(['变周期 · 偏差 1','变周期 · 偏差 2','变周期 · 偏差 3','变周期 · 50×50','固定 28 圈并错相 · 50×50','固定 28 圈并错相 · 收紧积分'],ids) for b in [c.loc[i]]])
def btable():
 return table(['卫星','首脉冲 h','次脉冲 h','入轨最大 Δv','后续最大 Δv','含余量 Δv','推进剂 g'],[[f'S{r.sat}',int(q.first_h),int(q.second_h),f'{r.max_insert:.4f}',f'{r.max_post:.4f}',f'{r.with30:.4f}',f'{r.kg220_30*1000:.1f}'] for r in dv.itertuples() for q in [plan[plan.sat==r.sat].iloc[0]]])
def period():
 q=n[(n.case=='hybrid1')&(n.kind=='total')]
 return table(['累计','最低高度 km','最近距离 km','五星占比','纯星可解率','最大 Δv','总点火数'],[[f'{v.year} 年',f'{v.min_alt_km:.2f}',f'{v.sep_km:.2f}',f'{v.ge5:.3f}%',f'{v.sat_avail:.5f}%',f'{v.dv_max:.3f}',v.burns] for v in q.itertuples()])
def catable():
 return table(['星对','任务日','无偏差参考','56 圈','56 / 28 圈','28 圈','28 圈并错相'],[[f'S{r.sat1}–S{r.sat2}',f'{r.day:.2f}',*[f'{v:.2f}' for v in (r.ref_km,r.economy,r.hybrid1,r.noavoid,r.guard1)]] for r in tca.itertuples()])
def perdraw():
 return table(['误差样本','原最少星数','现最少星数','原最近距离 km','现最近距离 km','原五星占比','现五星占比'],[[i+1,int(r.sat_min),int(s.sat_min),f'{r.sep:.3f}',f'{s.sep_km:.3f}',f'{r.ge5:.2f}%',f'{s.ge5:.2f}%'] for i,(r,s) in enumerate(zip(baseline.sort_values('alias').itertuples(),h.itertuples()))])
def margin_table():
 return table(['比冲 s','按星分配合计 g','统一装载每星 g','统一装载合计 g'],[[int(x.isp),f'{x.sum_kg*1e3:.1f}',f'{x.common_kg*1e3:.1f}',f'{x.common_fleet_kg*1e3:.1f}'] for x in p[(p.scheme=='hybrid')&(p.margin==.30)].itertuples()])
nom=h.loc['hybrid1']
low=m[(m.case.isin(['hybrid1','hybrid2','hybrid3','hybrid50','stress','fallback']))&(m['mode']>=3)].dv_mps
near=read('hybrid_schedule')
base1=c.loc['plain']
econ=c.loc['economy']
text=f"""# 八星 ELFO 星座的十年轨道维持与推进剂预算

**建议采用双脉冲入轨修正，常规每 56 圈检查一次相位，预计近接时局部加密到 28 圈。** 保持上轮六面八星的初始根数，按三个留出入轨样本重跑十年。变周期策略把最差间距从 {baseline.sep.min():.2f} km 提高到 {h.sep_km.min():.2f} km。沙克尔顿坑底 P1 的 5,260,321 个分钟样本中，每组都至少可见四颗卫星。

**预算建议**　按 250 kg 干质量、220 s 有效比冲和 30% 规划余量，每星统一配置 {ex.common_mps:.1f} m/s 的可用 Δv，约需 {ex.common_kg*1000:.1f} g 推进剂，八星约 {ex.common_fleet_kg:.3f} kg。该项只覆盖本次入轨误差修正、相位维持及三个预报近接窗口。整星装载量还需另计转移、捕获、部署、姿态控制、额外避碰、故障恢复、处置和不可用余量。

[六面初始根数](inputs/solution/design.csv) · [前一轮无轨控研究](../joint_10y/index.html) · [17 个工况对照](data/comparison.csv) · [推进剂预算](data/propellant.csv)

## 1　怎样执行这套策略

| 环节 | 控制动作 | 采用的参数 |
|---|---|---|
| 入轨修正 | 估算初始状态偏差，先瞄准参考位置，再修正速度方向和轨道能量 | 八星均在第 1 小时修正一次。S1、S2、S3、S8 在第 19 小时再修正，S4、S5、S6、S7 在第 22 小时再修正 |
| 常规维持 | 在预排的参考远月点附近复核星历，预测下一检查点的沿轨时间差 | 第二次修正至少一天后遇到的首个参考远月点开始，随后每 56 圈一次。预计偏差超过 4 s 才点火 |
| 提前避碰 | 在无误差参考星历中筛出小于 20 km 的近接，将相关星对沿轨向相反方向调整 | S3、S4、S5 在相应窗口局部改为每 28 圈检查，单星目标提前或滞后不超过 6 s |
| 返回常态 | 逐星设定下一检查点的相位偏移，近接过后将目标恢复为零 | 每次事件涉及两星，每星分别执行建立偏移、维持偏移和恢复三次指令。窗口指令不受常规死区限制 |

这里的“圈”按原始参考轨道的远月点序号计数。常规间隔约 {nom.decision_days:.1f} 天，局部加密间隔约 {sig.decision_days:.1f} 天。检查与点火分开计数，4 s 是下一检查点预测相位差的触发门限，无法将实际相位误差始终限制在 4 s 内。三组十年样本的最大检查点相位差为 {max(h.lead_max):.2f} s。

## 2　十年效果及策略选择

{perdraw()}

未控对照为同一组实际输入误差、相同 32×32 引力和太阳光压条件下的原始传播。变周期控制后最差近月点高度为 {h.min_alt_km.min():.2f} km。纯卫星几何可解率为 {rng(h.sat_avail,5)}%，纯星 PDOP ≤ 10 占 {rng(h.pdop10,2)}%。加入三信标后，VDOP 与 GDOP 中位数分别约为 {nom.v50:.3f} 和 {nom.g50:.3f}。星数达标时仍可能遇到几何病态，分钟统计也不能保证采样点之间始终满足条件。

![十年逐年性能](annual.png)

### 三组样本的策略比较

{samples()}

表内 Δv 均为 m/s。点火数是八星合计，按样本 1、2、3 排列。平均 Δv 先逐星累加脉冲大小，再对八星取算术平均。推进剂按各星分别换算后相加，不含余量。固定 56 圈策略的总耗量较低。若优先留出更大星间距，可选择固定 28 圈并错相。综合近接间距、点火次数和燃料，采用变周期策略。

### 同一组入轨偏差的受控对照

{result_rows()}

比较基线使用首轮平衡型入轨时机、28 圈检查和 1 s 门限。其余方案都用第 1 小时与第 19 或 22 小时的低消耗修正组合、4 s 门限。样本 1 中，变周期较固定 56 圈多点火 {int(nom.burns-econ.burns)} 次，平均每星多消耗 {nom.dv_mean-econ.dv_mean:.4f} m/s，最近间距扩大 {nom.sep_km-econ.sep_km:.2f} km。较固定 28 圈并错相少点火 {int(sig.burns-nom.burns)} 次，最近间距减少 {sig.sep_km-nom.sep_km:.2f} km。

### 变周期方案的累计结果

{period()}

采用样本 1。各任务年按日历周年计算，5 年为 1826 天，10 年为 3653 天。累计结果从初始历元直接统计。[分年度与累计数据](data/navigation.csv) · [全部点火与检查记录](data/maneuvers.csv)

## 3　避碰带来的间距收益

{catable()}

距离均为 km。以样本 1 为例，三次近接都在同一星对的参考事件前后 1 小时内重新搜索。留意不同策略的全局最近星对可以不同。变周期样本 1 的全局最近星对为 {nom.pair}，发生在第 {nom.tca_day:.2f} 天，间距 {nom.sep_km:.3f} km。

![近接事件对照](avoidance.png)

- 在参考星历中用 60 s 相对线段搜索短距离候选，再用原始月心惯性系星历做局部极值搜索。对距离小于 20 km 的三次预报事件，把相对位置和卫星速度投影到垂直于相对速度的平面，估计改变两星相位对错失距离的影响。按相反符号平分所需沿轨时间偏移，再限制单星最大偏移。
- 每个窗口先选择近接前最后一个 28 圈检查点，再保留它之前与之后各两个同间隔的检查点，和 56 圈常规序列合并。实际在近接前两次检查指定非零目标，近接后的第一次检查将目标调回零。变周期的三次事件共对应 18 个窗口点火指令。此数含本来就可能执行的相位维持，不能当作净增加的次数。
- 20 km 是参考星历的预警条件，10 km 是项目筛选线。这里只有预排窗口和受扰状态反馈，不含实时新目标发现、外部碎片、避碰概率或失联重规划。真实运行需基于更新后的星历、协方差和碰撞物尺寸再次筛查，评估操作后的次生近接。

[避碰窗口及目标](data/hybrid_schedule.csv) · [三次近接对照](data/avoidance.csv) · [各工况近接记录](data/close.csv)

## 4　按卫星核算推进剂

{btable()}

Δv 单位为 m/s。每星分别取 24 组双脉冲实际消耗中的最大值，以及 3 组 32×32、1 组 50×50 及 2 组附加压力工况的变周期长弧中后续维持加避碰的最大值。这两个最大值可能来自不同样本。把两项相加再乘 1.30，得到各星规划值。按星差异化配给共需 {ex.sum_kg:.3f} kg。若八星使用相同装载量，取最大值向上取整到 0.1 m/s，得到每星 {ex.common_mps:.1f} m/s。

![预算分解](budget.png)

{margin_table()}

推进剂估算按 [NASA 理想火箭方程](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/ideal-rocket-equation/) 计算。以末端干质量 250 kg 为基准，mₚ = 250 × [exp(Δv / (9.80665 × Isp)) − 1]。比冲和余量为自行选定的规划假设。GMAT 采用恒定 250 kg 的[瞬时脉冲](https://documentation.help/GMAT/ImpulsiveBurn.html)模型，未将质量消耗反馈至光压加速度。

**硬件约束**　变周期及其压力工况中，维持和避碰脉冲范围为 {low.min()*1000:.4f} 至 {low.max()*1000:.3f} mm/s，最小约为 {low.min()*250:.5f} N·s。需要核对实际最小冲量、推力方向、定轨时延、连续点火寿命与推进系统残余量。只凭上表无法确定贮箱容积和整星发射加注量。30% 为演算余量，没有统计置信水平。

[各星 Δv 分项](data/sat_costs.csv) · [预算取值依据](data/envelope.csv) · [比冲与余量敏感性](data/propellant.csv)
"""

strs=c.loc['stress']
fb=c.loc['fallback']
text+=f"""
## 5　入轨样本、高阶引力和精度复核

{tests()}

- 上轮保留的 24 组入轨误差均按月心惯性系各轴独立高斯分布生成，位置 1σ 为 100 m，速度 1σ 为 0.1 m/s。用 4 至 24 号共 21 组筛选修正时机与控制参数。1 至 3 号用于独立的长弧复核，这三组在上轮无控仿真中均存在低于 10 km 的近接。
- 对 24 组共 192 颗次实际执行 GMAT 双脉冲修正，其中 21 组仅重算最初两天，另外 3 组取十年仿真的前两个脉冲。单星双脉冲 Δv 中位数为 {mc.total.median():.4f} m/s，最大值 {mc.total.max():.4f} m/s。第二次点火后相对参考位置的偏差中位数 {mc.post_m.median():.1f} m，最大值 {mc.post_m.max():.1f} m。对准速度后仍有位置偏差，没有把航天器直接重置到参考状态。
- **附加压力测试**　将样本 1 中 S5 替换为位置偏差最大的第 23 组，将 S8 替换为修正消耗最高的第 9 组。其余六星保持原轨迹，形成一组人为组合的十年验证案例。最近间距 {strs.sep_km:.2f} km，最少可见 {int(strs.sat_min)} 星，至少五星占 {strs.ge5:.3f}%，单星最大总 Δv 为 {strs.dv_max:.4f} m/s。该组合与原试验共享轨迹，不能用来扩大独立样本数。压力工况最大相位差 {strs.lead_max:.2f} s，超过初筛 18 s 偏好值。
- **事后加密试验**　对同一个压力样本，只将第二脉冲时估计位置偏差超过 500 m 的 S5 改为全程每 28 圈检查，保留同样的错相目标。全星座检查点最大相位差变为 {fb.lead_max:.2f} s，最小间距变为 {fb.sep_km:.2f} km，点火数由 {int(strs.burns)} 次变为 {int(fb.burns)} 次，S5 多消耗 {z[(z.case=='fallback')&(z.sat==5)].total.iloc[0]-z[(z.case=='stress')&(z.sat==5)].total.iloc[0]:.4f} m/s。500 m 是看到偏差后选取的试验门限，尚未独立验证。
- 50×50 仅对入轨样本 1 单独提高引力阶次，继续跟踪 32×32 参考轨迹。收紧积分对照只针对固定 28 圈主动错相，改为精度设置 1e−11、最大步长 900 s。所有 {len(c)} 个工况各自的最低高度和最近距离事件均以 GMAT 最大步长 1 s 局部复算，最大绝对差 {abs(a.err_m).max():.3f} m。变周期和固定周期使用相同的动力学与误差设置。局部检验不代表整个十年星历的精度。
- 观察到的工程门槛包括最低球面高度 ≥ 100 km、最小星间距 ≥ 10 km、分钟样本至少四星，以及加三座信标后 VDOP 和 GDOP 中位数分别低于 1.8 和 2.5。三组长期偏差样本不能给出在轨可靠度，也不能证明严格冻结、闭环稳定域或连续参数全局最优。

从原始 GMAT 点火前状态和定轨误差序列，独立回算了 {int(cmdcheck.checks.sum()):,} 个检查点的指令与死区判定，最大矢量差为 {cmdcheck.max_command_difference_mmps.max():.2e} mm/s。该检验确认控制公式和日志一致，不评估推力器实际执行精度。[逐星检验](data/command_validation.csv)

[192 颗次双脉冲结果](data/initial_gmat.csv) · [留出样本及训练样本的原始偏差](inputs/solution/errors.csv) · [1 s 局部检验](data/events_checked.csv) · [样本 1 的首脉冲检查](data/impulse.csv)

## 6　联合优化的计算方法

### 动力学与观测假设

沿用六面八星和半长轴 9750 km。初始历元为 2026-12-01 00:00 UTC。GMAT R2026a 按 Luna / BodyInertial 月心惯性系给定状态，Luna / BodyFixed 月固系计算坑底可见性，地月及太阳位置按 DE405。月球引力 GRGM900C 32×32，地球、太阳为点质量第三体。球形光压取 5 m²、Cr = 1.4、1361 W/m²。RK89 精度设置 1e−10，最大步长 1500 s。预排时间按初始历元加累计秒数确定，每颗星独立连续积分，点火改变速度，不重置状态，星间无动力学耦合。相同的受力、初值与指令序列复用同一条轨迹。

检查点的定轨误差假定为位置每轴 5 m、速度每轴 0.1 mm/s。点火采用 0.5% 的共同幅值相对误差及每轴 0.05 mm/s 的附加误差，均指零均值高斯误差的 1σ。按卫星、初始偏差组和检查时刻生成独立随机数，随机种子基数为 20261223。观测误差只加在控制器输入上。点火误差加入实际施加的速度增量。未加入共同系统偏差、推力器故障、漏检及姿态变化。这些参数和第 1 小时即可完成定轨的假设，均需结合实际测控系统复核。

### 入轨修正、相位预测和保护窗口

1. 首次修正时间选 1、3、6、12 h，转移时长选 3、6、9、12、18、21、27 h。沿 GMAT 参考轨迹积分月心二体引力梯度的变分方程，用位置对速度的敏感度求第一脉冲。对条件数大于 1000 的转移矩阵不作反解。第二次按当前估计位置求与参考轨道同能量的速度大小，将速度方向指向该历元的参考速度方向。
2. 低耗方案以双脉冲均值加 0.1 倍第 95 百分位选取时机。平衡方案对均值另加 0.25 倍 Δv 第 95 百分位、0.00025 倍位置偏差第 95 百分位（m）、0.015 倍绝对漂移率第 95 百分位（s/天）及 0.006 倍速度残差第 95 百分位（mm/s）。另试延迟首次修正、加大位置和漂移惩罚。入轨初筛只作线性估算，最终以 GMAT 脉冲日志为准。
3. 按参考远月点附近的位置差估计相位时间差 τ = Δr·vᵣ / |vᵣ|²，正值代表提前。比能差为 Δε，下一检查间隔为 Δt，参考瞬时半长轴为 a。用一阶式 τ预测 = τ − 3a Δε Δt / μ 判断是否触发。沿参考速度方向给出 Δv = [μ(τ − τ目标)/(3a Δt) − Δε] / |vᵣ|。长度、时间采用 km、s，μ 取 4902.800066 km³/s²。控制指令和执行误差均在 GMAT 的任务序列中计算。
4. 第一轮为 4 组入轨规则 × 8 个周期（7、14、21、28、42、56、84、112 圈）× 5 个相位门限（0、1、2、4、6 s）× 5 组保护规则（关闭，或 18、20、22、25 km 触发）。四组主动规则分别以 20、22、24、28 km 为期望距离，单星相位偏移限 9 s。第二轮以低耗修正和 56 圈为基础，围绕三次 20 km 内的参考事件，搜索 14 或 28 圈加密、2 / 4 / 6 s 门限、0 / 2 / 4 km 额外目标距离与 4 至 9 s 单星偏移上限。
5. 初筛使用一阶相位与相遇平面近似，按 28 天 0.012 s/天的漂移率标准差随间隔平方根缩放，代表筛选时未建模扰动，仅用于策略排序。初筛偏好所有样本间距 ≥ 14 km、间距第 5 百分位 ≥ 15 km、各样本最大相位绝对值的第 95 百分位 ≤ 12 s 且最大值 ≤ 18 s。它们是初筛余量，与最终 GMAT 工程筛选线分开。按实际长弧复核后，变周期三组中最大相位绝对值达到 {h.lead_max.max():.2f} s，应保留该预测误差。
6. 评分 J = 平均单星 Δv + 0.3 × 各样本八星最大 Δv 的第 95 百分位 + 0.00032 × 平均单星点火数 + 0.0015 × 相位峰值的第 95 百分位 + 0.005 × max(0, 18 − 间距第 5 百分位)。各量按 m/s、次、s、km 取数，权重为本次方案比较所选。先看初筛余量再按 J 从小到大排序。800 组固定周期与 108 组变周期组合的首位分别为 {eff.iloc[0].score:.5f} 和 {sel.score:.5f}。实际 GMAT 只运行入围策略和指定对照，不将 908 组近似评估表述为 908 组十年 GMAT 结果。

### 结果计算

各脉冲区间分别用五次位置样条重采样，避免把点火前后不连续的速度混合。按原项目 20 m DEM 和 0.5° 方位地平线在 P1 逐分钟评估可见卫星，三座信标等权、同步且全程可用。用径向速度变号和位置样条定位每圈近月点。28 个星对按分钟相对线段筛选，在原始月心惯性位置上局部搜索最近距离。10 km 为工程分析门槛，未推算实际碰撞概率。时间按起始历元加经过秒数，未预报未来闰秒。

[固定周期 800 组](data/grid.csv) · [变周期 108 组](data/hybrid_grid.csv) · [修正时机初筛](data/insert_rank.csv) · [初始修正时机](data/chosen_insertion.csv) · [参考近接](data/encounters.csv)

## 7　复算与文件说明

[各工况参数与误差样本](data/cases.csv) · [CSV 格式的计算结果](data/comparison.csv)

在本目录下用新的英文工作目录复算。需要本项目 scripts 和 data，Python 环境见[依赖清单](src/requirements.txt)与[版本记录](src/versions.txt)。默认 GMAT 可执行文件为 D:/gmat-win-R2026a/bin/GmatConsole.exe，可用 --gmat 指定。示例命令会运行八颗卫星、重算完整分钟网格和局部极值，并与归档数据比较。

~~~powershell
python src/replay.py --case hybrid1 --work D:/gmat_work/replay_ops --jobs 4
~~~

- hybrid1、hybrid2、hybrid3 为变周期三组长弧，hybrid50 为样本 1 的高阶引力验证，stress 为附加压力测试，fallback 为压力样本单星加密。economy、econ2、econ3、econ50 为固定 56 圈组。guard1、guard2、guard3、higher、tighter 为固定 28 圈主动避碰及其对照。plain 为平衡型入轨修正基线，noavoid 是 28 圈关闭主动避碰的对照。
- [GMAT 文件映射](gmat/manifest.csv)列出每个工况的八条轨迹和日志。单星脚本的两项输出改为相对路径，单独运行多份脚本会复用文件名，推荐使用复算入口自动分配独立文件。dv 文件中依次为任务秒、A1 修正儒略日、指令类型、三个实际施加的 Δv 分量（km/s）、相位提前量、比能差、目标相位和未加执行误差的标量指令。
- [点火记录](data/maneuvers.csv)的 mode 为 0 时跳过，1 和 2 是入轨两次修正，3 为常规相位维持，4 包括主动窗口内的偏移和恢复。表中时间和速度已转换为天、m/s，部分诊断列保留原单位。窗口点火的 Δv 包含常规维持分量，计算额外避碰成本应与关闭窗口的配对仿真比较。
- [搜索与控制代码](src/)保留离散搜索、GMAT 指令生成与复核方法。重建搜索需要上轮原始参考星历及误差星历 D:/gmat_work/joint10。新工作目录 D:/gmat_work/ops10 保留本轮积分输出，归档脚本复算单个工况无需依赖这两套大文件。
"""
(dst/'README.md').write_text(text,encoding='utf-8')
