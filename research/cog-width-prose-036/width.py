"""Matched continuation crossing address dimension and terminal feed-forward width."""
from prose import P,torch,SEEDS,base
from scope035 import np,s,make_rows,change,jobs,measure,read,training,panels033
from concurrent.futures import ProcessPoolExecutor
from torch import nn
from torch.nn import functional as F
import json,hashlib,itertools,widelayer
OLD=P.parent/'cog-directive-scope-035'
MARKS=['Log','Desk','Local file','Daily memo']
def put(name,x):(P/name).write_text(json.dumps(x,separators=(',',':')))
class LastFF(nn.Sequential):
    def forward(self,x):return super().forward(x[:,-1:])
def setup(seed,addr,wide):
    torch.manual_seed(seed);m=base(seed);m.requires_grad_(False);l,b=m.m.parent.core.blocks;l.__class__=widelayer.RegisterAwareLayer
    torch.manual_seed(seed+36000)
    if addr>24:
        for field in ('address','readaddr'):
            old=getattr(l,field);obj=nn.Linear(128,8+addr)
            with torch.no_grad():
                obj.weight.mul_(.05);obj.bias.mul_(.05);obj.weight[:32].copy_(old.weight);obj.bias[:32].copy_(old.bias)
            setattr(l,field,obj)
    old=b.ff;size=1560+30000*int(wide);torch.manual_seed(seed+36100)
    new=LastFF(nn.Linear(128,size),nn.GELU(),nn.Linear(size,128))
    with torch.no_grad():
        new[0].weight[:1560].copy_(old[0].weight);new[0].bias[:1560].copy_(old[0].bias)
        new[2].weight.zero_();new[2].weight[:,:1560].copy_(old[2].weight);new[2].bias.copy_(old[2].bias)
    b.ff=new
    for field in (new,l.address,l.readaddr):field.requires_grad_(True)
    # Final loss reads only the final position. No downstream layer reads earlier terminal FF outputs.
    opt=torch.optim.AdamW([{'params':list(l.address.parameters())+list(l.readaddr.parameters()),'lr':.0004},
            {'params':list(new[0].parameters()),'lr':.00016},
            {'params':list(new[2].parameters()),'lr':.00016*1560/size}],weight_decay=.001)
    return m,opt
def data(seed):
    rng=np.random.default_rng(seed+36300);seq=[]
    test=read(OLD/'last-panel.json')+read(OLD/'confirm.json');ban={panels033.key(w) for w,n,p in test};names={v for w,n,p in test for v in n}
    for w,n,*_ in training(seed+36300):
        if panels033.key(w) in ban or names.intersection(n):continue
        p=panels033.words(rng,7,'first');mk=MARKS[len(seq)%4];src=int(rng.integers(2))
        rows=[(change(t,mk),y) for t,y in make_rows(w,n,p,src,'match','far')]
        seq.append(rows)
        if len(seq)==64:break
    assert len(seq)==64;return seq
def address_stats(m,ds):
    native=widelayer.delta;records=[]
    def trace(k,v,q,g,b):
        ak=k[torch.arange(len(k))[:,None],at];eig=torch.linalg.eigvalsh(ak@ak.transpose(1,2)).clamp_min(1e-10);f=eig/eig.sum(1,keepdim=True)
        records.extend(torch.stack(((-f*f.log()).sum(1).exp(),eig[:,0],(ak[:,:,24:]**2).sum(-1).mean(1)),1).tolist())
        return native(k,v,q,g,b)
    for mk in MARKS:
        strings=[change(make_rows(w,n,p,0,'match','far')[0][0],mk) for w,n,p in ds]
        at=torch.tensor([[j for j,c in enumerate(t) if c in '0123'] for t in strings])[:,[0,1,3,4]]
        try:widelayer.delta=trace;m(s.old.ids(strings))
        finally:widelayer.delta=native
    return np.mean(records,0).tolist()
def worker(job):
    seed,addr,large=job;torch.set_num_threads(1);m,opt=setup(seed,addr,large);seq=data(seed);held=read(OLD/'last-panel.json');out={}
    ds=held[:16];evaluation={mk:list(jobs(ds,mk,'ordinary')) for mk in MARKS}
    nbytes=0
    for step in range(65):
        if step in (0,16,64):
            with torch.no_grad():
                scores={mk:measure(m,batches,len(ds)) for mk,batches in evaluation.items()}
                out[step]=dict(scores=scores,params=sum(p.numel() for p in m.parameters()),address=address_stats(m,ds),bytes=nbytes)
            put(f'w-{seed}-{addr}-{large}.json',out)
        if step==64:break
        rows=seq[step];x=s.old.ids([t for t,y in rows]);y=torch.tensor([y for t,y in rows]);nbytes+=x.numel()
        z=m(x)[:,-1];loss=F.cross_entropy(z,y);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.);opt.step()
    # Disjoint confirmation worlds and an unseen header.
    ds=held[16:];out['confirm']={}
    with torch.no_grad():
        for mk in MARKS+['Weather report']:out['confirm'][mk]=measure(m,list(jobs(ds,mk,'ordinary')),len(ds))
    put(f'w-{seed}-{addr}-{large}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        for addr,wide in itertools.product((24,96),(0,1)):list(ex.map(worker,[(s,addr,wide) for s in SEEDS]))
