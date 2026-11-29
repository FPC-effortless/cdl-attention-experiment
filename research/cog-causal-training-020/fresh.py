from causal_fit import *
import transfer
def run(job):
    seed,arm,opened=job
    m=s.setup(seed,False);tag=f'{arm}-{opened}'
    m.load_state_dict(torch.load(ROOT/f'{seed}-{tag}.pt',weights_only=True))
    original=s.setup
    try:
        s.setup=lambda *args:m
        transfer.ROOT=ROOT/f'joint-{tag}';transfer.ROOT.mkdir(exist_ok=True)
        transfer.run((seed,-1))
    finally:s.setup=original
if __name__=='__main__':
    torch.set_num_threads(1)
    best=json.loads((ROOT/'selection.json').read_text())['winner']
    with ProcessPoolExecutor(5) as ex:list(ex.map(run,[(seed,a,0) for seed in s.SEEDS for a in ('ordinary','paired',best)]))
