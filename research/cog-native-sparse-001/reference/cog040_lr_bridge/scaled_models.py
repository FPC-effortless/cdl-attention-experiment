"""Parameterized exact REPAIR-009 operations for source-qualified recall comparison."""
import argparse,hashlib,importlib.util,json,math,sys,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
P=Path(__file__).parent
SOURCE_SHA='eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8'
WIDTHS=(96,448); VOCAB=8192; ARMS=('HH','GQA','HA')

def load_source(d):
    p=P/'model.py';assert hashlib.sha256(p.read_bytes()).hexdigest()==SOURCE_SHA
    name='exact_009_width_'+str(d);sp=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);m.D=d
    return m

def count(m):return sum(p.numel() for p in m.parameters())
def bytes_of(x):
    if torch.is_tensor(x):return x.numel()*x.element_size()
    if isinstance(x,(tuple,list)):return sum(bytes_of(t) for t in x)
    return 0

def same(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b

class Scaled(nn.Module):
    def __init__(self,source,d,arm,ff,seed):
        super().__init__();self.arm=arm;self.width=d;self.ff=ff;self.seed=seed
        torch.manual_seed(seed)
        self.parent=source.NativeLM('A0' if arm=='GQA' else 'HH',ff=(ff,ff))
        if arm=='HA':
            # Physical second-layer replacement, keeping exact parent operations.
            q=source.GQA(ff)
            with torch.no_grad():
                for m in q.modules():
                    if isinstance(m,nn.Linear):m.weight.normal_(0,1/math.sqrt(m.in_features));m.bias.zero_() if m.bias is not None else None
            self.parent.core.blocks[1]=q;self.parent.kinds='HA';self.parent.payload_map[1]=nn.Identity();self.parent.payload_probe[1]=nn.Identity()
        # Same shared lexical initialization in all arms. Avoid RNG coupling to FF width.
        gen=torch.Generator().manual_seed(seed+8801);e=nn.Embedding(VOCAB,d)
        with torch.no_grad():e.weight.copy_(torch.randn(VOCAB,d,generator=gen)*.02)
        self.parent.core.emb=e
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+8802);self.parent.local=source.Local()
    def features(self,x,state=None):
        m=self.parent;h,last,ax=m.local(x,m.core.emb,None if state is None else state[1]);ss=[]
        for i,l in enumerate(m.core.blocks):
            st=None if state is None else state[0][i]
            if m.kinds[i]=='H':h,s=l(h,ax,m.payload_map[i],st,None)
            else:h,s=l(h,st,None)
            ss.append(s)
        return m.core.norm(h),(ss,last)
    def forward(self,x,state=None,carry=False):
        h,s=self.features(x,state);z=F.linear(h,self.parent.core.emb.weight);return (z,s) if carry else z
    def query_loss(self,x,y):
        h,_=self.features(x);mask=y!=-100;return F.cross_entropy(F.linear(h[mask],self.parent.core.emb.weight),y[mask])

def build(d,arm,seed):
    src=load_source(d);base=Scaled(src,d,'HH',4*d,seed);target=count(base)
    if arm=='HH':return base,target
    trial=Scaled(src,d,arm,1,seed);n=count(trial);ff=1+round((target-n)/(4*d+2));assert ff>0
    m=Scaled(src,d,arm,ff,seed);assert abs(count(m)-target)/target<=.002
    assert torch.equal(m.parent.core.emb.weight,base.parent.core.emb.weight) and same(m.parent.local.state_dict(),base.parent.local.state_dict())
    return m,target

def run(d,arm,seed=123):
    # Use exact original source generator without reducing vocabulary or scoring space.
    import boundary as b
    xx,yy,_=b.build(4,843828734);x=torch.from_numpy(xx);y=torch.from_numpy(yy)
    m,target=build(d,arm,seed);m.eval()
    with torch.no_grad():
        # Exact parent forward vs sparse projection and streamed shell.
        a,st=m(x,carry=True);p=m.parent(x);assert torch.equal(a,p),(arm,d)
        z1,s1=m(x[:,:19],carry=True);z2,s2=m(x[:,19:],s1,True);err=float((a-torch.cat((z1,z2),1)).abs().max());assert err<3e-5
        f=x.clone();f[:,32:]=0;causal=float((a[:,:32]-m(f)[:,:32]).abs().max());assert causal<3e-5
        loss1=F.cross_entropy(a.flatten(0,1),y.flatten());loss2=m.query_loss(x,y);assert abs(float(loss1-loss2))<1e-5
    m.train();o=torch.optim.AdamW(m.parameters(),lr=.0015,betas=(.9,.95),weight_decay=.01)
    def step():
        o.zero_grad(set_to_none=True);t=time.monotonic();l=m.query_loss(x,y);assert torch.isfinite(l);l.backward();g=nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(g);o.step();return float(l.detach()),time.monotonic()-t
    l1,t1=step();weights={k:v.detach().clone() for k,v in m.state_dict().items()};import copy
    osd=copy.deepcopy(o.state_dict());rng=torch.get_rng_state();l2,t2=step();n,_=build(d,arm,seed);n.load_state_dict(weights);oo=torch.optim.AdamW(n.parameters(),lr=.0015,betas=(.9,.95),weight_decay=.01);oo.load_state_dict(osd);torch.set_rng_state(rng);oo.zero_grad(set_to_none=True);l=n.query_loss(x,y);l.backward();nn.utils.clip_grad_norm_(n.parameters(),1.);oo.step();assert float(l.detach())==l2 and same(n.state_dict(),m.state_dict()) and same(oo.state_dict(),o.state_dict())
    r=dict(width=d,arm=arm,seed=seed,parameters=count(m),target=target,ff=m.ff,state_bytes_per_sequence=bytes_of(st)//len(x),parent_output_exact=True,sparse_loss_error=abs(float(loss1-loss2)),streaming_error=err,causality_error=causal,optimizer_restart_exact=True,steps=2,engineering_only=True,scientific_fits=0,seconds_first_update=t1,seconds_second_update=t2)
    (P/f'preflight-{d}-{arm}.json').write_text(json.dumps(r,indent=2)+'\n');print(r,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--width',type=int,choices=WIDTHS,required=True);p.add_argument('--arm',choices=ARMS,required=True);a=p.parse_args();sys.path.insert(0,str(P.parent));torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);run(a.width,a.arm)
