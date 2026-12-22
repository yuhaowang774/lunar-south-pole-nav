"""Choose the simplest near-best verified layout and produce standalone GMAT artifacts."""
import json,shutil,itertools
import numpy as np
import pandas as pd
from gmat_bank import OUT,WORK,ROOT,run
from gen_elfo_gmat import START,render,A,INC,AOP,M_to_TA
from optimize_elfo import B,C0,C3,los,dops,H_FLOOR,SEP,metrics
from validate_elfo import reference,validate

def compare():
    frames=[]
    for folder in sorted(OUT.glob('e*/validation.csv')):
        table=pd.read_csv(folder)
        table['ecc']=int(folder.parent.name[1:4])/1000
        table['run']=folder.parent.name
        frames.append(table)
    df=pd.concat(frames,ignore_index=True)
    df['worstScore']=np.maximum(df.score,df.test_score)
    df['minHeight']=np.minimum(df.minAlt,df.test_minAlt)
    df['minDist']=np.minimum(df.sep_km,df.test_sep_km)
    df['fewest']=np.minimum(df.minSat,df.test_minSat)
    df['valid']=(df.minHeight>=H_FLOOR)&(df.minDist>=SEP)&(df.fewest>=5)&(df.test_satOnlyAvail==100)&(df.satOnlyAvail==100)
    df=df.sort_values('worstScore')
    df.to_csv(OUT/'comparison.csv',index=False)
    return df

def pick(df):
    feasible=df[df.valid]
    near=feasible[feasible.worstScore<=1.02*feasible.worstScore.min()]
    return near.sort_values(['planes','worstScore']).iloc[0]

def diagnostics(x):
    H=np.ascontiguousarray(los(x).transpose(1,0,2))
    h=np.linalg.norm(x,axis=2)-1737.4
    ids=np.arange(8)
    vis,v,p,g=dops(H,ids,C3)
    _,v0,p0,g0=dops(H,ids,C0)
    # Cross-check the fast Schur complement implementation on the actual samples.
    gram=H.transpose(1,2,0)@H.transpose(1,0,2)
    for c,vd,pd_,gd in [(C3,v,p,g),(C0,v0,p0,g0)]:
        inv=np.linalg.inv(gram+c)
        diag=inv.diagonal(axis1=1,axis2=2)
        assert np.allclose(np.sqrt(diag[:,2]),vd,rtol=1e-6)
        assert np.allclose(np.sqrt(diag[:,:3].sum(1)),pd_,rtol=1e-6)
        assert np.allclose(np.sqrt(diag.sum(1)),gd,rtol=1e-6)
    details=pd.DataFrame(dict(minute=np.arange(len(x)),minHeight=h.min(1),satellites=vis,
        VDOP3=v,PDOP3=p,GDOP3=g,VDOP0=v0,PDOP0=p0,GDOP0=g0))
    details.to_csv(OUT/'timeline_56d.csv',float_format='%.6f',index=False)
    rows=[]
    for i in range(56):
        s=slice(i*1440,(i+1)*1440+1)
        rows.append(dict(day=i+1,minHeight=h[s].min(),**metrics(H[:,s],ids,True)))
    pd.DataFrame(rows).to_csv(OUT/'daily.csv',index=False)
    tests=[('nominal',ids,C3),('satellite_only',ids,C0)]
    for i in range(8):
        tests.append((f'loss_S{i+1}',np.delete(ids,i),C3))
    for i in range(3):
        b=np.delete(B,i,axis=0)
        tests.append((f'loss_B{i+1}',ids,b.T@b))
    rows=[]
    for name,idx,c in tests:
        n,vt,pt,gt=dops(H,idx,c)
        rows.append(dict(scenario=name,minSat=n.min(),available_pct=(gt<1e6).mean()*100,
            V50=np.median(vt),V95=np.percentile(vt,95),P50=np.median(pt),P95=np.percentile(pt,95),
            G50=np.median(gt),G95=np.percentile(gt,95),Gmax=gt.max(),PDOPle10_pct=(pt<=10).mean()*100))
    pd.DataFrame(rows).to_csv(OUT/'sensitivity.csv',index=False)

def export(row):
    layout=json.loads(row.layout)
    e=row.ecc
    tag=f'cert{round(e*1000)}_{int(row.planes)}'
    tag+=row.run[4:]
    x=reference(tag,layout,e)
    print('56 days',validate(x))
    diagnostics(x)
    spec=dict(epochUTC=START,axes='Luna BodyInertial',output='Luna BodyFixed',
        SMA_km=A,ecc=e,INC_deg=INC,AOP_deg=AOP,layout=layout,
        layout_columns=['RAAN_deg','mean_anomaly_deg'])
    table=[]
    for j,(r,m) in enumerate(layout):
        h=np.linalg.norm(x[:,j],axis=1)-1737.4
        table.append(dict(satellite=f'S{j+1}',RAAN_deg=r,M_deg=m,TA_deg=M_to_TA(m,e),
                         minHeight_km=h.min(),minDay=h.argmin()/1440))
    pd.DataFrame(table).to_csv(OUT/'elements.csv',index=False)
    shutil.copyfile(WORK/(tag+'.script'),ROOT/'gmat'/'optimized_56d.script')
    shutil.copyfile(WORK/(tag+'.out'),OUT/'gmat_56d.log')
    (OUT/'selected.json').write_text(json.dumps(spec,indent=2),encoding='utf8')
    for j,day in enumerate((1,10,19),1):
        ep=f'{day:02} Dec 2026 00:00:00.000'
        t=f'optimized_ep{j}'
        pos=run(t,layout,1,ep,e)
        assert np.linalg.norm(pos,axis=2).min()-1737.4>H_FLOOR
        shutil.copyfile(WORK/(t+'.script'),ROOT/'gmat'/f'elfo8_ep{j}.script')
        shutil.copyfile(WORK/(t+'.txt'),ROOT/'data'/f'elfo8_moonfixed_60s_ep{j}.txt')

if __name__=='__main__':
    df=compare()
    print(df[['ecc','planes','worstScore','minHeight','minDist','fewest','valid']].to_string(index=False))
    choice=pick(df)
    print(choice.layout)
    export(choice)
