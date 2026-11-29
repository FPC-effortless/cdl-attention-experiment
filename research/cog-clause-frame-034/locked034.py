from limit034 import *
import panels033
def new_panel():
    extra=read(PREV/'worlds.json')+panel()+read(ROOT/'worlds.json')+read(ROOT/'panel2.json')
    for seed in SEEDS:extra.extend((w,n,None) for w,n,*_ in training(seed+3400)[:352])
    panels033.dump=lambda name,d:dump(name,d)
    panels033.write('panel3.json',seed_value=34889,exclude=extra,size=48)
@torch.inference_mode()
def check(job):
    seed,variant=job;torch.set_num_threads(1)
    from candidate032 import load_candidate032
    if variant=='parent':m=base(seed)
    elif variant=='broad':m=load_candidate032(seed)
    elif variant=='gain':m=load_gain(seed)
    else:m=limited(seed,list(map(float,read(ROOT/'limit-choice.json')['best'].split('_'))))
    records=read(ROOT/'panel3.json');out={k:evaluate(m,records,k) for k in (*MARKS,'Town','Daily memo')}
    dump(f'locked-{seed}-{variant}.json',out)
if __name__=='__main__':
    new_panel()
    with ProcessPoolExecutor(3) as ex:
        for tag in ('parent','broad','gain','limit'):
            if tag=='limit':
                while not (ROOT/'limit-choice.json').exists():time.sleep(1)
            list(ex.map(check,[(s,tag) for s in SEEDS]))
