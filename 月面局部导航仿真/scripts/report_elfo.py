"""Write the course-project results note using only verified, exported tables."""
import json,shutil
import pandas as pd
from gmat_bank import WORK, OUT, ROOT
from gen_elfo_gmat import T
from select_elfo import pick
df=pd.read_csv(OUT/'comparison.csv')
sel=pick(df)
fixed=pick(df[df.ecc==0.8])
best=df[df.valid].sort_values('worstScore').iloc[0]
conf=json.loads((OUT/'selected.json').read_text())
assert json.loads(sel.layout)==conf['layout'] and sel.ecc==conf['ecc']
def describe(row):
    items=json.loads(row.layout)
    return '，'.join(f'Ω = {r}°（M = '+ '、'.join(str(m)+'°' for a,m in items if a==r)+'）' for r in sorted({a for a,m in items}))
def script_of(row):
    tag=f'cert{round(row.ecc*1000)}_{int(row.planes)}'
    tag+=row.run[4:]
    return WORK/(tag+'.script')
shutil.copyfile(script_of(fixed),ROOT/'gmat'/'fixed_e800_56d.script')
shutil.copyfile(script_of(best),ROOT/'gmat'/'lowest_score_56d.script')
s=pd.read_csv(OUT/'sensitivity.csv').set_index('scenario')
sat=s.loc['satellite_only']
nom=s.loc['nominal']
counts={p.parent.name:int(pd.read_csv(p).unique_layouts.sum()) for p in sorted(OUT.glob('e*/counts.csv'))}
lines=[f'''# 沙克尔顿坑底 8 星星座联合优化

## 选型结论

推荐 **{int(sel.planes)} 个初始轨道面**，偏心率 **{sel.ecc:.3f}**。{describe(sel)}。编号见 [逐星轨道根数](elements.csv)。M 为初始平近点角，生成器求解开普勒方程，再把转换后的真近点角 TA 写入 GMAT。

- 共同参数为半长轴 9750 km、倾角 63.2°、近月点幅角 90°，二体周期约 {T/3600:.3f} h。初始近月点高度约 {9750*(1-sel.ecc)-1737.4:.1f} km。
- 2026-12-01 00:00 UTC 起连续 56 天，无轨控。最低球面高度 {sel.minHeight:.1f} km，最少可见 {int(sel.fewest)} 星，按分钟样本之间的相对直线段估算的最小星间距离约 {sel.minDist:.1f} km。
- **限定原偏心率 0.800**，推荐 {describe(fixed)}。两段较差的综合指标为 {fixed.worstScore:.4f}，最低球面高度 {fixed.minHeight:.1f} km。[固定偏心率 GMAT 文件](../gmat/fixed_e800_56d.script)
- 推荐构型的两段综合指标分别为 {sel.score:.4f} 和 {sel.test_score:.4f}。较差段指标为 {sel.worstScore:.4f}，比固定偏心率组的推荐构型低 {(1-sel.worstScore/fixed.worstScore)*100:.1f}%。[推荐构型 GMAT 文件](../gmat/optimized_56d.script)

![联合优化结果](overview.png)

## 用户端性能

同一沙克尔顿坑底用户（−89.6601°，129.1721°），20 m LOLA DEM，0.5° 方位分箱。以同一接收机钟差、同步测距源和等权独立观测为假设。信标按项目原 DEM 站址持续可见。下表涵盖全部 80,641 个分钟采样点，DOP 无量纲。

| 场景 | VDOP 中位数 | VDOP P95 | PDOP 中位数 | GDOP 中位数 | GDOP P95 | PDOP ≤ 10 占比 |
|---|---:|---:|---:|---:|---:|---:|''']
for title,no in [('仅 8 星',sat),('8 星＋3 信标',nom)]:
    lines.append(f'| {title} | {no.V50:.3f} | {no.V95:.3f} | {no.P50:.3f} | {no.G50:.3f} | {no.G95:.3f} | {no.PDOPle10_pct:.2f}% |')
lines.append(f'''
逐一移除一颗卫星、保留 3 信标时，最差一次 GDOP P95 为 {s.loc[s.index.str.startswith('loss_S'),'G95'].max():.3f}。逐一移除一座信标、保留 8 星时，相应值为 {s.loc[s.index.str.startswith('loss_B'),'G95'].max():.3f}。[失效试验](sensitivity.csv) · [逐日数据](daily.csv) · [逐分钟数据](timeline_56d.csv)

## 方案比较

每个轨道面数量仅列出实际复核且通过约束的最佳结果。P95 是第 95 百分位数。每段的综合指标为 3 信标场景下 (GDOP P95 + VDOP P95) / 2，比较两段中的较大值，越小越好。考虑项目成本，在最低值上浮 2% 的范围内优先选面数少的方案，随后选指标低者。2% 是工程取舍，未据此估算发射费用。

| e | 轨道面数 | 前 28 天指标 | 后 28 天指标 | 最低高度 km | 最少可见星 | 最小星间距离 km |
|---|---:|---:|---:|---:|---:|---:|''')
for x in df[df.valid].sort_values('worstScore').drop_duplicates(['ecc','planes']).itertuples():
    lines.append(f'| {x.ecc:.3f} | {x.planes} | {x.score:.4f} | {x.test_score:.4f} | {x.minHeight:.1f} | {x.fewest:.0f} | {x.minDist:.1f} |')
lines.append(f'''
[全部入围结果及失败项](comparison.csv) 包含 {len(df)} 次 56 天复核，其中 {int(df.valid.sum())} 次通过。test_ 前缀代表后 28 天，该段的时间以第 28 天为零点。进入参考球面后的轨迹没有物理意义，相关段不计算 DOP。

## 为什么更换原构型

原生成器所用 MJ2000Eq 以地球 J2000 赤道定向。现采用原点 Luna、轴系 BodyInertial 初始化轨道，以 Luna BodyFixed 报告月固系坐标。[GMAT 坐标系定义](https://documentation.help/GMAT/CoordinateSystem.html)

在新参考系内重新给定相同数值的轨道根数会改变物理轨道。修正后的 0°/60° 以及上一轮 0°/180° 方案都在传播约 5.731 天后首次低于半径 1737.4 km 的参考球面。30 s 和 60 s 步长的结果一致。[基准复核](baseline_first_day.csv) 只给出首日几何与首次越界时刻。不能把三次单日重置仿真当作连续在轨验证。

## 搜索与复核方法

1. GMAT R2026a，LP165P 20×20 月球重力场，地球和太阳点质量引力，关闭太阳光压。先建立 28 天、60 s 步长的独立轨迹库。卫星之间没有引力耦合，故可按绝对时刻组合星历。没有用单星时间平移代替不同初始相位。
2. 两组偏心率分别为 0.800 与 0.772。主网格 Ω 为 0° 至 330°，间隔 30°，M 为 0° 至 345°，间隔 15°。原偏心率额外加入 Ω = 195°、225°、255°、285° 及 220°、250°、280°，后三者的 M 间隔为 45°。共 696 条单星轨迹。第二组把初始近月点提高到 485.6 km，用于检验高度余量与几何性能的取舍。
3. 搜索 1 到 8 个初始轨道面，允许不等星数，随机种子 20261201。以规则和非规则构型初始化，在 960 个随机时刻筛选，惩罚可见星偏少的时段，通过相位交换、平移和更改所属轨道面迭代 28 代。各组最多取 150 个候选按完整 40,321 个时刻重排。首轮搜索 e=0.800 共 {counts['e800']:,} 种、e=0.772 共 {counts['e772']:,} 种。单面入围方案的无信标几何接近退化。
4. 每组按轨道面数复核领先构型。增加 56 天预筛，取 M 为 0°、90°、180°、270° 的试验轨道，四者均达到 65 km 的 RAAN 进入第二轮 2 至 5 面搜索。第二轮分别检查 {counts['e800_screened']:,} 和 {counts['e772_screened']:,} 种，可能与首轮重复。[预筛结果](probes.csv)
5. 追加相位搜索使用 e=0.772、Ω = 0°、210°、330° 的 72 条 56 天星历，重新检查双面与三面布局。每 19 分钟抽样，按两段较大指标排序，每组取最多 130 种逐分钟复算，通过筛选的领先者再用 GMAT 同时传播 8 星。[相位复核](e772_refined/by_plane.csv)
6. 入围构型在 GMAT 中 8 星同时传播 56 天。初筛固定步长个别运行触发精度警告，最终采用自适应 RK89、0.01 至 300 s、误差参数 1e−11、超限停止，三次样条重采样到 60 s。推荐构型前 28 天与初筛星历的最大三维位置差约 {sel.maxDiff_km*1000:.1f} m。另用直接矩阵求逆对推荐星座的 DOP 进行全时段数值校验。
7. 最终要求每段球面高度至少 50 km、星间距离粗筛至少 10 km、至少 5 星可见且无信标几何在所有样本可解。各阈值为本次比较假设。后段参与了筛选，不是独立的样本外性能保证。

这些结果只支持指定历元、指定地点和有限搜索范围内的选型。球面高度和星间距离未纳入定轨误差、星体尺寸、月面沿轨地形与避碰概率。尚未证明长期冻结、全基地连续覆盖或实际测距精度。后续需要长周期轨道根数漂移与维持代价分析。[NASA 月球导航星座设计研究](https://ntrs.nasa.gov/api/citations/20250006883/downloads/AAS_25_758_LDN_design_v7.pdf)

## 无轨控延长试验

以推荐方案同一初态传播，设置 365 天上限，任一卫星触及 1737.4 km 参考球面即终止。最大步长分别为 [300 s](../gmat/boundary.script) 和 [60 s](../gmat/boundary60.script)。两次试验均由 S8 首先越界。其高度在约 60.1363 天首次降至 50 km，约 72.0918 天达到参考球面，两次终止时刻相差约 0.002 s。[数值对照](boundary_check.csv) · [300 s 日志](check.log) · [60 s 日志](check60.log)

该判据不含真实地形，不能当作实际碰撞预报。56 天内的导航几何结论仍按原评价窗报告。当前构型不能满足更长任务期的无控高度要求。全局最优性还需在规定的离散域或连续域内给出有效下界。工程选取的 2% 容差没有这样的证明作用。

## 项目文件与复算

- [推荐方案](selected.json) · [GMAT 脚本](../gmat/optimized_56d.script) · [运行日志](gmat_56d.log) · [初始布局图](../figures/fig1_elfo_constellation_3d.png)
- 原参考系脚本、星历、结果和已覆盖的静态图保存在 legacy_mj2000eq。data 与 results 的 ep1、ep2、ep3 仍为 12 月 1、10、19 日分别重置根数的 24 h 兼容实验。连续结果使用本目录下的 CSV。results/rtk_verify_log.txt 已按新星历复算，RTK 没有参与择优。课程报告、11 页汇报、逐页讲稿以及[首日星座动画](../figures/elfo_3d_rotation_loop.mp4)已按推荐构型更新。三次单日 RTK 试验、首日示意图与连续 56 天统计分别标注。
- 在月面局部导航仿真目录运行下列命令。需要 Python、NumPy、SciPy、pandas、Numba、Matplotlib 和 GMAT。默认 GMAT_CONSOLE 为 D:/gmat-win-R2026a/bin/GmatConsole.exe，ELFO_WORK 为 D:/gmat_work/elfo_body_v1，换机器时可用同名环境变量重设。已有 GMAT 文件输出路径为本机绝对路径，直接运行需对应目录存在。按需修改 GMAT_WORKERS 限制并发数。

```powershell
python scripts/gmat_bank.py
python scripts/optimize_elfo.py
python scripts/validate_elfo.py 0.8 0.772
python scripts/check_regular.py 0.8
python scripts/probe_elfo.py
python scripts/robust_elfo.py 0.8 0.772
python scripts/refine_elfo.py
python scripts/select_elfo.py
python scripts/postprocess.py
python scripts/make_figures.py
python -X utf8 scripts/verify_rtk.py full_dual > results/rtk_verify_log.txt
python scripts/plot_optimization.py
python scripts/report_elfo.py
```

课程图表另用 [56 天几何表](geometry56.csv)、[分源加权表](weighted56.csv) 和 [S8 延长传播记录](boundary_check.csv)。scripts/course56.py 读取 optimized_56d.script 的原始输出。scripts/course_figures.py 另读两次延长传播的 boundary.txt、boundary60.txt，路径为 D:/gmat_work/course56。首日动画使用 [月心惯性系脚本](../gmat/animation_ep1.script) 输出的 inertial.txt，复制到 data/animation_inertial.txt 后运行 scripts/animate_elfo.py。动画另需 Pillow、OpenCV 和 FFmpeg。原 build_rtk_slide.py 用于旧版课件首次插页，本次 11 页课件已含该页。
''')
(OUT/'README.md').write_text('\n'.join(lines),encoding='utf8')
