"""Independently generated final panel for the selective follow-up."""
from selective035 import *
from candidate032 import load_candidate032
from gain034 import load_gain
def generate():
    extra=read(HERE/'screen.json')+read(HERE/'confirm.json')
    hist=sum([read(ROOT/f) for f in ('worlds.json','panel2.json','panel3.json')],[])
    prior=extra+hist+read(ROOT.parent/'cog-endpoint-distill-033'/'third-panel.json')+read(ROOT.parent/'cog-endpoint-distill-033'/'worlds.json')
    for seed in SEEDS:prior.extend((w,n,None) for w,n,*_ in training(seed+3400)[:352])
    ban={panels033.key(w) for w,_,_ in prior};words={v for _,_,p in prior if p for v in p}
    names=sorted({v for _,n,_ in hist for v in n}-{v for _,n,_ in extra for v in n})
    rng=np.random.default_rng(35281);rng.shuffle(names);out=[]
    while len(out)<32:
        ids=rng.permutation(4);v=rng.integers(4,size=4)
        if v[0]==v[1] or len(set(v))==4:continue
        w=(ids.tolist(),v.tolist(),int(rng.integers(2)),int(rng.choice([i for i in range(4) if i not in v[:2]])))
        p=panels033.words(rng,7,'first')
        if panels033.key(w) in ban or any(y in words for y in p):continue
        ban.add(panels033.key(w));words.update(p);out.append((w,[names.pop() for _ in range(4)],p))
    store('last-panel.json',out)
@torch.inference_mode()
def check(job):
    seed,name=job;torch.set_num_threads(1)
    if name=='selective':
        import time
        while not (HERE/'select-choice.json').exists():time.sleep(1)
        c=Controller();c.load_state_dict(torch.load(HERE/f'controller-{seed}.pt',weights_only=True));m=Selective(seed,c.eval());m.operating=read(HERE/'select-choice.json')['best']
    elif name=='033':m=base(seed)
    elif name=='032':m=load_candidate032(seed)
    else:m=load_gain(seed)
    ds=read(HERE/'last-panel.json');out={}
    for k in ('Log','Desk','Local file','Daily memo','Note','Weather report'):
        out[k]=measure(m,list(jobs(ds,k,'ordinary')),len(ds))
    store(f'last-{name}-{seed}.json',out)
if __name__=='__main__':
    generate()
    with ProcessPoolExecutor(3) as ex:
        for k in ('033','032','034','selective'):list(ex.map(check,[(s,k) for s in SEEDS]))
