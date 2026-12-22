from common import *
base=np.array([[.72,57.482988197292,90,o,m] for o,m in [(0,45),(0,90),(0,225),(0,255),(0,285),(210,0),(210,165),(210,225)]])
if __name__=='__main__':pool(lambda j:run(f'base/s{j+1}',base[j]),range(8))
