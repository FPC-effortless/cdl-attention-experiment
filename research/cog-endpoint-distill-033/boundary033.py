"""Learn endpoint vetoes with causal byte context at the start and end of each word."""
from fit033 import *
from test033 import data
def features(x,history=None):
    # The 32-byte rolling history makes the same local features available at a chunk boundary.
    prefix=x.new_zeros((len(x),32)) if history is None else history
    seq=torch.cat((prefix,x),1);b,t=seq.shape
    def alpha(a):return ((65<=a)&(a<=90))|((97<=a)&(a<=122))
    ix=torch.arange(t,device=x.device)[None,:].expand_as(seq);blank=(seq==32)|(seq==9)
    # Last non-letter before the just-ended word, then last nonblank before its start.
    nonletter=torch.where(~alpha(seq),ix,0).cummax(1).values
    start=torch.cat((ix[:,:1]*0,nonletter[:,:-1]+1),1)
    sig=torch.where(~blank,ix,0).cummax(1).values
    p=sig.gather(1,(start-1).clamp_min(0));prev=seq.gather(1,p)
    prev=torch.where((ix-p)<=31,prev,0);length=(ix-start).clamp(0,31)
    def cat(a):
        # Generic ASCII punctuation retains its identity; letters and digits share classes.
        return torch.where(alpha(a),1,torch.where((a>=48)&(a<=57),2,a)).clamp(0,127)
    vals=torch.cat((F.one_hot(cat(prev),128),F.one_hot(cat(seq),128),F.one_hot(length,32)),-1).float()
    return vals[:,32:],seq[:,-32:]
class Boundary(nn.Module):
    def __init__(self,context):
        super().__init__();self.context=context
        self.net=nn.Sequential(nn.Linear(288+(128 if context else 0),32),nn.Tanh(),nn.Linear(32,2))
    def forward(self,b,h):
        return self.net(torch.cat((b,h),-1) if self.context else b)
class BModel(nn.Module):
    def __init__(self,m,head,threshold):
        super().__init__();self.m=m;self.h=head;self.threshold=threshold
        l=m.parent.core.blocks[0]
        def load(mod,args,z):
            pred=head(self.b,args[0]).sigmoid()
            # Suppression is permitted only where the incumbent attempts to load.
            risk=(pred>threshold)&(z>0)
            self.risk=risk[...,1:2]
            return z.masked_fill(risk[...,0:1],-24)
        l.load_key.register_forward_hook(load)
        l.sample_match.register_forward_hook(lambda mod,args,z:z.masked_fill(self.risk,-24))
    def forward(self,x,state=None,carry=False):
        self.b,hist=features(x,None if state is None else state[1])
        z=self.m(x,state=None if state is None else state[0],carry=carry)
        return (z[0],(z[1],hist)) if carry else z
@torch.no_grad()
def corpus(seed):
    rng=np.random.default_rng(seed+33305);m=model(seed);l=m.parent.core.blocks[0];obs=[];raw=[];sam=[]
    hooks=[l.load_key.register_forward_hook(lambda mod,args,z:(obs.append(args[0]),raw.append(z),None)[-1]),l.sample_match.register_forward_hook(lambda mod,args,z:sam.append(z))]
    sets=[[] for _ in range(6)]
    for i,(w,n,*_) in enumerate(training(seed+3300)[:192]):
        src=i%2;p=words(rng,int(rng.choice((4,5,6,7,8,9))),str(rng.choice(('wide','first','middle','last'))))
        rand=words(rng,int(rng.integers(2,9)),'wide')[0]
        if rand in ('Log','Note','Memo','Item','Desk','Ink','List'):rand='Entry'
        novel=str(rng.choice(['Book','Map','Entry',rand,'Other '+rand]))
        for mark in ('Log',novel):
            texts=[change(make_rows(w,n,p,src,'match','near' if i%3==0 else 'far')[j][0],mark) for j in (0,4)]
            x=s.old.ids(texts);b,_=features(x);m(x);ctx=obs.pop();teacher=torch.cat((raw.pop(),sam.pop()),-1).clamp(-18,18)
            for j,t in enumerate(texts):
                idx=[k for k in range(1,len(t)) if t[k-1].isalpha() and not t[k].isalpha()]
                a={r.end()-1 for r in re.finditer(re.escape(mark)+':',t)};rule=t.index('.',t.index('Rule: '));revision=t.index(p[src]+':')+len(p[src])
                for k in idx:
                    # Assert/revision labels are training-only, and rule/source endpoints remain explicitly permitted.
                    label=[float(k in a and k!=rule),float(k in a and k!=revision)]
                    for target,value in zip(sets,[b[j,k],ctx[j,k],teacher[j,k],torch.tensor(label),float(mark=='Log'),float(k==rule or k==revision)]):target.append(value if isinstance(value,torch.Tensor) else torch.tensor(value))
    for h in hooks:h.remove()
    return [torch.stack(a) for a in sets]
def load_bound(seed,tag):
    _,ctx,anc,thr=tag.split('_');h=Boundary(int(ctx));h.load_state_dict(torch.load(ROOT/f'bound-{seed}-{ctx}-{anc}.pt',weights_only=True))
    return BModel(model(seed),h,float(thr)).eval()
def screen(seed):
    torch.set_num_threads(1);b,h,z,y,log,positive=corpus(seed);out={}
    for ctx,anchor in itertools.product((0,1),(0,2)):
        torch.manual_seed(seed);head=Boundary(ctx);opt=torch.optim.AdamW(head.parameters(),lr=.004);rng=np.random.default_rng(seed+33717)
        for i in range(420):
            ix=rng.integers(len(y),size=256);v=head(b[ix],h[ix]);target=y[ix];a=log[ix,None];teacher=z[ix].sigmoid()
            endpoint=F.binary_cross_entropy_with_logits(v,target,reduction='none')*(1+4*target+3*positive[ix,None])
            # BCE distillation through a soft veto at incumbent load opportunities.
            pol=(teacher*(1-(z[ix,:1]>0).float()*v.sigmoid())).clamp(1e-6,1-1e-6)
            keep=F.binary_cross_entropy(pol,teacher,reduction='none')
            loss=((1-a)*endpoint+a*anchor*keep).mean();opt.zero_grad();loss.backward();opt.step()
        torch.save(head.state_dict(),ROOT/f'bound-{seed}-{ctx}-{anchor}.pt')
        with torch.no_grad():
            for t in (.3,.6,.85):
                tag=f'bound_{ctx}_{anchor}_{t}';m=BModel(model(seed),head,t)
                out[tag]={k:evaluate(m,dev(),k) for k in ('Log','List','Ink','New tag')}
    dump(f'bdev-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(screen,SEEDS))
    files=[json.loads((ROOT/f'bdev-{s}.json').read_text()) for s in SEEDS]
    base=np.array([json.loads((ROOT/f'devbase-{s}.json').read_text())['Log'] for s in SEEDS]).sum((0,1))
    ranks={}
    for k in files[0]:
        v=np.array([[d[k][mark] for mark in ('Log','List','Ink','New tag')] for d in files]).sum((0,2))
        ranks[k]=[int(v[0,1]>=base[1] and v[0,2]>=base[2]),int(v[1:,1].min()),int(v[:,2].sum()),int(v[0,1])]
    best=max(ranks,key=ranks.get);dump('bchoice.json',dict(best=best,ranks=ranks))
