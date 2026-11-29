"""Prespecified single-axis checks matched to the 96-by-32 confirmation."""
from scale037 import *
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(train,[(seed,(k,p,.0005,1.,0),128,f'axis-{seed}-{k}-{p}',True) for k,p in ((24,32),(96,8)) for seed in S]))
