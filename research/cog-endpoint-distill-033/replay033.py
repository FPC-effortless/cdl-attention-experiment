"""Factorial rollback of COG-032 endpoint vetoes on the original Fresh C answers."""
from fit033 import *
from candidate032 import load_candidate032
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);d={}
    for restore_load,restore_sample in itertools.product((0,1),repeat=2):
        m=load_candidate032(seed);l=m.parent.core.blocks[0]
        if restore_load:
            assert len(l.load_key._forward_hooks)==1;l.load_key._forward_hooks.popitem()
        if restore_sample:
            assert len(l.sample_match._forward_hooks)==2;l.sample_match._forward_hooks.popitem()
        d[f'{restore_load}-{restore_sample}']=evaluate(m,third(),'Log')
    dump(f'rollback-{seed}.json',d)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
