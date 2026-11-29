"""Frozen-model confirmation on fresh combinations and the natural count counterfactuals."""
from backbone import *
from countqa import rendered,ids
from time import sleep
def generate():
    old=read(OLD/'confirm.json')+read(OLD/'screen.json')+read(OLD/'last-panel.json')
    earlier=sum((read(OLD.parent/'cog-clause-frame-034'/f) for f in ('panel2.json','panel3.json','worlds.json')),[])
    banned={panels033.key(w) for w,n,p in old+earlier};blocked={v for w,n,p in old for v in n}
    sources={v for w,n,p in old+earlier for v in p}
    for seed in SEEDS:
        for w,n,*_ in training(seed+36300):banned.add(panels033.key(w));blocked.update(n)
        for item in data(seed):
            for t,y in item:sources.add(t.split()[1].rstrip('.'))
    blocked.update(v for w,n,p in earlier for v in n)
    names=[''.join(x) for x in itertools.product('ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz','abcdefghijklmnopqrstuvwxyz') if ''.join(x) not in blocked]
    rng=np.random.default_rng(36621);rng.shuffle(names);worlds=[]
    while len(worlds)<48:
        w=(rng.permutation(4).tolist(),rng.integers(4,size=4).tolist(),int(rng.integers(2)),0)
        if w[1][0]==w[1][1] or len(set(w[1]))==4:continue
        w=(*w[:3],int(rng.choice([j for j in range(4) if j not in w[1][:2]])))
        if panels033.key(w) in banned:continue
        p=panels033.words(rng,7,'first')
        if any(z in sources for z in p):continue
        banned.add(panels033.key(w));sources.update(p);worlds.append((w,[names.pop() for _ in range(4)],p))
    put('fresh.json',worlds)
@torch.inference_mode()
def run(job):
    seed,ch,addr=job;torch.set_num_threads(1)
    f=P/f'back-{seed}-{ch}-{addr}.pt'
    if ch==0:m=base(seed)
    else:
        while not (f.with_suffix('.json')).exists():sleep(2)
        m=build(seed,ch,addr);m.load_state_dict(torch.load(f,weights_only=True))
    ds=read(P/'fresh.json');res={}
    for mk in MARKS+['Weather report']:res[mk]=measure(m,list(jobs(ds,mk,'ordinary')),len(ds))
    overlap=[]
    if ch:
        # Use a prehook to capture actual keys from the address projection. Recover normalized k.
        buf=[];l=m.m.parent.core.blocks[0]
        h=l.address.register_forward_hook(lambda mod,args,z:buf.append(F.normalize(z[...,8:],dim=-1)))
        for mk in MARKS:
            for off in range(0,48,16):
                strings=[change(make_rows(w,n,p,0,'match','far')[0][0],mk) for w,n,p in ds[off:off+16]]
                m(s.old.ids(strings));keys=buf.pop();a=torch.tensor([[i for i,c in enumerate(t) if c in '0123'] for t in strings])[:,[0,1,3,4]]
                k=keys[torch.arange(len(keys))[:,None],a];gr=k@k.transpose(1,2);ev=torch.linalg.eigvalsh(gr);pr=ev.clamp_min(1e-12)/4
                overlap.extend(torch.stack([ev[:,0],(-pr*pr.log()).sum(1).exp(),(k[:,:,24:]**2).sum(-1).mean(1)],1).tolist())
        h.remove()
    out=[]
    for r in read(P/'counts.json'):
        if r['digit'] not in (2,3):continue
        pair=[]
        for swap in (False,True):
            t,y=rendered(r,swap);st=None
            for chunk in ids(t+'\nQuestion: '+r['question']+'\nAnswer in one digit: ').split(192,1):z,st=m(chunk,state=st,carry=True)
            z=z[0,-1];pair.append((y,int(z.argmax()),int(z[48:52].argmax())))
        out.append((r['id'],pair))
    put(f'confirm-{seed}-{ch}-{addr}.json',dict(scores=res,geometry=overlap,counts=out))
if __name__=='__main__':
    generate()
    with ProcessPoolExecutor(3) as ex:
        for ch,a in [(0,24),(128,24),(128,96),(384,24),(384,96)]:list(ex.map(run,[(s,ch,a) for s in SEEDS]))
