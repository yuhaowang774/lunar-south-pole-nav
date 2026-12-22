from analyse import *
if __name__=='__main__':
 f=pd.read_csv('solution/design.csv')
 def propagate(i):
  run(f.label[i],f.loc[i,EL].to_numpy(),exact=f'seed/s{i+1}')
 pool(propagate,range(8),int(sys.argv[1]))
 evaluate('solution/nominal',list(f.label))
 Path('solution/winner.txt').write_text('solution/nominal')

