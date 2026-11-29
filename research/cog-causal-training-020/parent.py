from causal_fit import *
def run(seed):
    model=s.setup(seed,False)
    data=s.assess(model,seed,True,True)
    (ROOT/f'audit-{seed}-parent-0.json').write_text(json.dumps(data))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,s.SEEDS))
