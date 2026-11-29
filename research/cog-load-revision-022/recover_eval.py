"""Recompute the auxiliary evaluations from the saved checkpoints."""
from supervise import *
def saved(args):evaluate(*args)
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(5) as ex:list(ex.map(saved,itertools.product(SEEDS,(0,2),(0,1))))
