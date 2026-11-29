"""Match the 384-step full-task continuation on steps, prompts and learning rate."""
from causal_fit import *
import causal_fit
if __name__=='__main__':
    causal_fit.ROOT=ROOT/'duration384'
    causal_fit.ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(4) as ex:list(ex.map(fit,[(seed,arm,0,384) for seed in s.SEEDS for arm in ('ordinary','paired')]))
