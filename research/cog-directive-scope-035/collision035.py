"""Change the ordinary header to an actual source word, preserving fact and question labels."""
from learned035 import *
def transformed(ds,style):
    # Work one world at a time so the same header is used in its two counterfactuals.
    buckets=defaultdict(list)
    for wi,(w,n,p) in enumerate(ds):
        marker=p[0] if style.startswith('collision') else ('Zebruny' if style=='unseen' else 'Log')
        for x,fields in jobs([(w,n,p)],'Log','ordinary'):
            for row,f in zip(x.tolist(),fields.T):
                t=bytes(row).decode('ascii').replace('Log:',marker+':')
                if style!='collision_padded':t=re.sub(' +',' ',t)
                f=f.copy();f[0]=wi;buckets[len(t)].append((t,f))
    for group in buckets.values():
        for i in range(0,len(group),48):
            batch=group[i:i+48];yield s.old.ids([t for t,f in batch]),np.array([f for t,f in batch]).T
@torch.inference_mode()
def run(seed):
    import time
    from candidate032 import load_candidate032
    from gain034 import load_gain
    torch.set_num_threads(1)
    while not (HERE/f'controller-{seed}.pt').exists():time.sleep(1)
    c=Controller();c.load_state_dict(torch.load(HERE/f'controller-{seed}.pt',weights_only=True));exact=Intervention(seed);exact.lock='cue';exact.control='floor'
    models={'033':base(seed),'032':load_candidate032(seed),'034':load_gain(seed),'learned':Learned(seed,c.eval()),'owner_floor':exact}
    ds=read(HERE/'confirm.json')[:24];out={}
    for style in ('Log','unseen','collision_padded','collision_compact'):
        data=list(transformed(ds,style));out[style]={k:measure(m,data,len(ds)) for k,m in models.items()};store(f'collision-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
