from search import *
def ids(text):
 return list(map(int,text.split('-')))
def bestof(top):
 # At least four visible is preferred, with five as the design target.
 q=top[(top.sep_est>=10)&(top.minSat>=4)]
 if len(q)>0:top=q
 return top.sort_values(['J','planes']).iloc[0]
def choose(group='solution'):
 x=pd.read_csv(group+'/ranking.csv');df=pd.read_csv('catalogue.csv')
 selected=bestof(x)
 eligible=x[x.minSat>=4]
 if len(eligible)==0:eligible=x
 # Include a candidate from every feasible plane-count group, the leading configurations
 # under high coverage, and choices with extra geometric margin.
 short=pd.concat([eligible.head(3),eligible.nlargest(1,'ge5'),eligible[eligible.sep_est>=20].head(1),eligible[eligible.sep_est>=30].head(1),x.drop_duplicates('planes'),x.nlargest(1,'ge5'),eligible.drop_duplicates('planes')]).drop_duplicates('ids')
 if selected['ids'] not in short.ids.values:raise ValueError('missing winner')
 save(short,group+'/shortlist')
 sel=df.loc[ids(selected.ids)].copy()
 sel.insert(0,'sat',['S'+str(i+1) for i in range(8)])
 sel['TA']=[TA(e,m) for e,m in zip(sel.ECC,sel.M)]
 save(sel,group+'/selection')
 return sel,short,df
def rescore(name,row):
 if Path(name+'/performance.csv').exists():
  q=pd.read_csv(name+'/performance.csv').iloc[-1].to_dict();f=pd.read_csv(name+'/orbits.csv')
  rate=np.mean(.5*f.delta_e+.002*f.delta_w+.0007*np.maximum(0.,180.-f.hmin))
  n=np.load(name+'/minutes.npz')['vs']
  return dict(**q,Jfull=(q['v95']+q['g95'])/2+3*np.mean(n<5)+10*np.mean(n<4)+45*np.mean(n<3)+rate+.015*max(0.,20.-q['sep'])+.1*max(0,3-q['sat_min'])+.4*max(0,2-q['sat_min']),planes=row.planes,ids=row.ids)
def do_all(group='solution'):
 sel,short,df=choose(group)
 outs=[]
 def test(item):
  i,row=item
  name=group+'/rank_'+str(i)
  if not Path(name+'/performance.csv').exists():evaluate(name,list(df.label.loc[ids(row.ids)]))
 pool(test,list(enumerate(short.itertuples())),2)
 for i,row in enumerate(short.itertuples()):
  name=group+'/rank_'+str(i)
  if not Path(name+'/performance.csv').exists():evaluate(name,list(df.label.loc[ids(row.ids)]))
  outs.append(rescore(name,row))
  save(pd.DataFrame(outs),group+'/compare')
 tab=pd.DataFrame(outs)
 tb=tab[(tab.sep>=10)&(tab.hp_min>=100)].copy()
 assert len(tb)
 if (tb.sat_min>=5).any():tb=tb[tb.sat_min>=5]
 elif (tb.sat_min>=4).any():tb=tb[tb.sat_min>=4]
 r=tb.sort_values('Jfull').iloc[0]
 print('best',r.to_string(),flush=True)
 sel=df.loc[ids(r.ids)].copy()
 sel.insert(0,'sat',['S'+str(i+1) for i in range(8)])
 sel['TA']=[TA(e,m) for e,m in zip(sel.ECC,sel.M)]
 save(sel,group+'/design')
 (root/group/'winner.txt').write_text(r['case'])
if __name__=='__main__':do_all(*sys.argv[1:])

