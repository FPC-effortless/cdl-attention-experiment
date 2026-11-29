from train028 import *
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(fit,[(seed,'2'+a+b) for a,b in itertools.product('01',repeat=2) for seed in SEEDS]))
