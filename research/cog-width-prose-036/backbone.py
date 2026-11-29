"""Net2Wider continuation with 384 recurrent channels and independent address width."""
from width import *
import types,copy
from study031 import install
from checkpoint033 import load_checkpoint
def expand(linear,input_mult=1,output_mult=1,input_groups=1,output_groups=1):
    old=linear.weight.detach();o,i=old.shape
    layer=nn.Linear(i*input_mult,o*output_mult,bias=linear.bias is not None)
    with torch.no_grad():
        # Sum-preserving unequal splits allow gradients to differ between cloned channels.
        weights=torch.rand(o,input_groups,input_mult,i//input_groups)+.75
        share=weights/weights.sum(2,keepdim=True)
        a=(old.reshape(o,input_groups,1,-1)*share).reshape(o,-1)
        layer.weight.copy_(a.reshape(output_groups,1,o//output_groups,-1).expand(-1,output_mult,-1,-1).reshape_as(layer.weight))
        if linear.bias is not None:layer.bias.copy_(linear.bias.reshape(output_groups,-1).repeat(1,output_mult).flatten())
    return layer
def norm(layer,scale=1):
    l=nn.LayerNorm(384,eps=layer.eps)
    with torch.no_grad():l.weight.copy_(layer.weight.repeat(3)*scale);l.bias.copy_(layer.bias.repeat(3)*scale)
    return l
def custom(l,D):
    cls=type(l);f=cls.forward;env=dict(f.__globals__,D=D);new=types.FunctionType(f.__code__,env,f.__name__,f.__defaults__,f.__closure__)
    l.__class__=type('Wide'+cls.__name__,(cls,),{'forward':new})
def build(seed,channels,addr):
    torch.manual_seed(seed);m=base(seed);b=m.m.parent;bs=b.core.blocks;bs[0].__class__=widelayer.RegisterAwareLayer
    torch.manual_seed(seed+36700)
    if channels==384:
        old=b.core.emb;b.core.emb=nn.Embedding(old.num_embeddings,384);b.core.emb.weight.data.copy_(old.weight.detach().repeat(1,3));b.core.norm=norm(b.core.norm,1/3)
        b.local.trunk[0]=expand(b.local.trunk[0],3,input_groups=5);b.local.out=expand(b.local.out,output_mult=3)
        for side in b.sides:
            side.norm=norm(side.norm);side.proj=expand(side.proj,output_mult=3);side.inp=expand(side.inp,3)
        for i,l in enumerate(bs):
            l.norm=norm(l.norm);l.norm2=norm(l.norm2);l.inp=expand(l.inp,3,3,output_groups=2)
            for k in ('address','payload','write','readaddr'):setattr(l,k,expand(getattr(l,k),3))
            l.direct=expand(l.direct,output_mult=3);l.combine=expand(l.combine,3,3);l.out=expand(l.out,3,3)
            if i==0:
                for k in ('encoder','load_key','sample_match'):setattr(l,k,expand(getattr(l,k),3))
            l.ff[0]=expand(l.ff[0],3);l.ff[2]=expand(l.ff[2],output_mult=3)
            custom(l,384)
        # Scope coefficients originally dot with a 128-channel context.
        ck=torch.load(P.parent/'cog-endpoint-distill-033'/f'COG033-{seed}.pt',weights_only=True)
        coef=ck['scope'];install(m.m,torch.cat((coef[:-1].repeat(3)/3,coef[-1:])),.5,0)
    l=bs[0]
    if addr>24:
        torch.manual_seed(seed+36701)
        for k in ('address','readaddr'):
            old=getattr(l,k);new=nn.Linear(channels,addr+8)
            with torch.no_grad():new.weight.mul_(.05);new.bias.mul_(.05);new.weight[:32].copy_(old.weight);new.bias[:32].copy_(old.bias)
            setattr(l,k,new)
    if channels==384:
        count=sum(p.numel() for p in m.parameters());add=round((8800000-count)/(2*(2*channels+1)))
        assert add>0
        for l in bs:
            a,b2=l.ff[0],l.ff[2];width=a.out_features+add;aa=nn.Linear(channels,width);bb=nn.Linear(width,channels)
            with torch.no_grad():
                aa.weight[:a.out_features].copy_(a.weight);aa.bias[:a.out_features].copy_(a.bias)
                bb.weight.zero_();bb.weight[:,:a.out_features].copy_(b2.weight);bb.bias.copy_(b2.bias)
            l.ff=nn.Sequential(aa,nn.GELU(),bb)
    return m.eval()
def optimization(m,channels):
    # Both arms adapt both residual blocks including recurrent gates, addresses and feed-forwards.
    m.requires_grad_(False);groups=[]
    for l in m.m.parent.core.blocks:
        for key in ('inp','out','address','readaddr','direct','combine','payload','write','ff'):
            part=getattr(l,key);part.requires_grad_(True)
            for p in part.parameters():
                rate=.0001*(128/channels if p.ndim==2 else 1)
                groups.append({'params':[p],'lr':rate})
    return torch.optim.AdamW(groups,weight_decay=.001)
def run(job):
    seed,channels,addr=job;torch.set_num_threads(1);m=build(seed,channels,addr);parent=base(seed)
    seq=data(seed);ds=read(OLD/'last-panel.json');bytes_seen=0
    with torch.no_grad():
        x=s.old.ids([seq[0][0][0]]);err=float((m(x)-parent(x)).abs().max())
        if addr==24:assert err<.002,(seed,err)
        _,st=m(x[:,:30],carry=True);chunk=float((m(x[:,30:],state=st)-m(x)[:,30:]).abs().max());assert chunk<.002
    opt=optimization(m,channels)
    # The terminal FF only needs its last token for the final-answer training loss.
    last=m.m.parent.core.blocks[-1];last.ff.__class__=LastFF
    for j,rows in enumerate(seq):
        x=s.old.ids([t for t,y in rows]);y=torch.tensor([y for t,y in rows]);bytes_seen+=x.numel()
        loss=F.cross_entropy(m(x)[:,-1],y);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.);opt.step()
    last.ff.__class__=nn.Sequential
    res=dict(parameters=sum(p.numel() for p in m.parameters()),bytes=bytes_seen,initial_max_logit_difference=err,initial_chunk_error=chunk,scores={})
    with torch.no_grad():
        for mk in MARKS+['Weather report']:
            res['scores'][mk]=measure(m,list(jobs(ds[16:],mk,'ordinary')),16)
    torch.save(m.state_dict(),P/f'back-{seed}-{channels}-{addr}.pt');put(f'back-{seed}-{channels}-{addr}.json',res)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        for channels,addr in itertools.product((128,384),(24,96)):list(ex.map(run,[(seed,channels,addr) for seed in SEEDS]))
