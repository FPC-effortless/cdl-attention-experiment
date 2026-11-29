"""Counterfactual distillation: match the parent's decisions at aligned assertion words."""
from boundary033 import *
from test033 import data
class PairHead(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(290,48),nn.Tanh(),nn.Linear(48,2))
    def forward(self,b,z):return self.net(torch.cat([b,z.clamp(-12,12)/6],-1))
class Paired(nn.Module):
    def __init__(self,parent,head,threshold):
        super().__init__();self.m=parent;self.head=head;self.t=threshold
        l=parent.parent.core.blocks[0]
        def ld(mod,args,z):
            # The parent sample score depends on the same causal context and fixed scope.
            other=l.sample_match.weight@args[0].transpose(1,2)
            other=other.transpose(1,2)+l.sample_match.bias
            self.risk=head(self.b,torch.cat((z,other),-1)).sigmoid()>self.t
            return z.masked_fill(self.risk[...,0:1],-24)
        l.load_key.register_forward_hook(ld)
        l.sample_match.register_forward_hook(lambda mod,args,z:z.masked_fill(self.risk[...,1:2],-24))
    def forward(self,x,state=None,carry=False):
        self.b,hist=features(x,None if state is None else state[1])
        z=self.m(x,state=None if state is None else state[0],carry=carry)
        return (z[0],(z[1],hist)) if carry else z
@torch.no_grad()
def trainset(seed):
    rng=np.random.default_rng(33473+seed);m=model(seed);l=m.parent.core.blocks[0];raw=[];samp=[]
    hooks=[l.load_key.register_forward_hook(lambda mod,args,z:raw.append((z,(l.sample_match.weight@args[0].transpose(1,2)).transpose(1,2)+l.sample_match.bias))),l.sample_match.register_forward_hook(lambda mod,args,z:samp.append(z))]
    bs=[];zs=[];ys=[];ws=[]
    for i,(w,n,*_) in enumerate(training(seed+3300)[:320]):
        src=i%2;p=words(rng,int(rng.choice([4,5,6,7,8,9])),str(rng.choice(('first','middle','last','wide'))))
        old=[make_rows(w,n,p,src,'match','near' if i%4==0 else 'far')[j][0] for j in (0,4)]
        def token():
            k=words(rng,int(rng.choice((3,4,4,4,5,6,7))),'wide')[0]
            return k if k not in ('Note','Memo','Item','Desk','Ink','List','New','Local','Log') else 'Book'
        mark=token() if i%3 else token()+' '+token().lower()
        for tag in ('Log',mark):
            texts=[change(t,tag) for t in old];x=s.old.ids(texts);b,_=features(x);m(x);z0,z1=raw.pop();actual=torch.cat((z0,samp.pop()),-1).sigmoid();z=torch.cat((z0,z1),-1)
            spans=[list(re.finditer(re.escape(tag)+':',t)) for t in texts]
            if tag=='Log':reference=torch.stack([actual[j,[r.end()-1 for r in spans[j]]] for j in range(2)])
            for j,t in enumerate(texts):
                labels=torch.zeros_like(actual[j]);important=torch.ones(len(t))
                for k,sm in enumerate(spans[j]):
                    inside=[v for v in range(sm.start()+1,sm.end()) if t[v-1].isalpha() and not t[v].isalpha()]
                    for v in inside:
                        ref=reference[j,k] if v==sm.end()-1 else torch.zeros(2)
                        diff=actual[j,v]-ref
                        # Predict whether this decision should be suppressed versus its matched clean event.
                        labels[v]=(diff>.18).float()
                        if tag!='Log' and actual[j,v,0]>.5 and ref[0]<.5:
                            labels[v,0]=1;labels[v,1]=float(ref[1]<.5)
                        important[v]=4
                rule=t.index('.',t.index('Rule: '));revision=t.index(p[src]+':')+len(p[src]);important[rule]=important[revision]=8
                ix=[v for v in range(1,len(t)) if t[v-1].isalpha() and not t[v].isalpha()]
                bs.append(b[j,ix]);zs.append(z[j,ix]);ys.append(labels[ix]);ws.append(important[ix]*(2 if tag=='Log' else 1))
    for h in hooks:h.remove()
    return [torch.cat(v) for v in (bs,zs,ys,ws)]
def train(seed):
    torch.set_num_threads(1);b,z,y,w=trainset(seed);torch.manual_seed(seed);head=PairHead();opt=torch.optim.AdamW(head.parameters(),lr=.004)
    rng=np.random.default_rng(seed+33700)
    for i in range(1000):
        ix=rng.integers(len(y),size=384);v=head(b[ix],z[ix]);loss=(F.binary_cross_entropy_with_logits(v,y[ix],reduction='none')*(1+4*y[ix])*w[ix,None]).mean()
        opt.zero_grad();loss.backward();opt.step()
    torch.save(head.state_dict(),ROOT/f'pair-{seed}.pt');out={}
    with torch.no_grad():
        for threshold in (.25,.5,.7,.85):
            m=Paired(model(seed),head,threshold);out[str(threshold)]={k:evaluate(m,dev(),k) for k in ('Log','Ink','List','New tag')}
    dump(f'pairdev-{seed}.json',out)
def load_pair(seed,t):
    h=PairHead();h.load_state_dict(torch.load(ROOT/f'pair-{seed}.pt',weights_only=True));return Paired(model(seed),h,t).eval()
def check(job):
    import test033 as e
    e.load=lambda seed,tag:load_pair(seed,float(tag.split('_')[1]));e.run(job)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(train,SEEDS));ds=[json.loads((ROOT/f'pairdev-{s}.json').read_text()) for s in SEEDS];r={};b=np.array([json.loads((ROOT/f'devbase-{s}.json').read_text())['Log'] for s in SEEDS]).sum((0,1))
        for t in ds[0]:
            a=np.array([[d[t][k] for k in ('Log','List','Ink','New tag')] for d in ds]).sum((0,2))
            r[t]=[int(a[0,1]>=b[1] and a[0,2]>=b[2]),int(a[1:,1].min()),int(a[:,2].sum())]
        best='pair_'+max(r,key=r.get);dump('pair-choice.json',dict(best=best,ranks=r));list(ex.map(check,[(s,best) for s in SEEDS]))
