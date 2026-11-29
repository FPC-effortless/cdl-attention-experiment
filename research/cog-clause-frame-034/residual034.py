from exp034 import *
from residuallayer import ResidualLayer
from boundary033 import features
from panels033 import write
class Fix(nn.Module):
    def __init__(self,cue):
        super().__init__();self.cue=cue;self.net=nn.Sequential(nn.Linear(69 if cue else 21,32),nn.Tanh(),nn.Linear(32,2))
    def forward(self,x):return self.net(x if self.cue else torch.cat((x[...,:11],x[...,59:]),-1))
class Residual(nn.Module):
    def __init__(self,seed,cue,t):
        super().__init__();self.m=base(seed).m;l=self.m.parent.core.blocks[0];l.__class__=ResidualLayer;l.fix=Fix(cue);l.collect=False;l.use_residual=True;l.cut=t
    @property
    def layer(self):return self.m.parent.core.blocks[0]
    def forward(self,x,state=None,carry=False):
        self.layer.frame,a=frame(x,None if state is None else state[1]);self.layer.guard_bytes,b=features(x,None if state is None else state[2])
        z=self.m(x,state=None if state is None else state[0],carry=carry)
        return (z[0],(z[1],a,b)) if carry else z
@torch.inference_mode()
def collect(seed):
    m=Residual(seed,False,.5);l=m.layer;l.collect=True;l.use_residual=False
    xs=[];ys=[];weight=[];rng=np.random.default_rng(seed+34331)
    for step,(w,n,*_) in enumerate(training(seed+3400)[:224]):
        src=step%2;p=words(rng,int(rng.choice((4,6,7,9))),str(rng.choice(('first','middle','last','wide'))))
        orig=[make_rows(w,n,p,src,'match','near' if step%3==0 else 'far')[j][0] for j in (0,4)]
        novel=words(rng,int(rng.integers(3,8)),'wide')[0]
        if novel in MARKS:novel='Other'
        mk=novel if step%3 else 'Old '+novel.lower()
        for mark in ('Log',mk):
            texts=[change(t,mark) for t in orig];l.samples=[];m(s.old.ids(texts))
            feat={i:v for i,v in l.samples};labels=[]
            for j,t in enumerate(texts):
                current=[]
                for r in re.finditer(re.escape(mark)+':',t):
                    edges=[i for i in range(r.start()+1,r.end()) if t[i-1].isalpha() and not t[i].isalpha()]
                    current.append(edges)
                labels.append(current)
            if mark=='Log':clean=[[float(feat[e[-1]][j,-3]*(1-feat[e[-1]][j,-1])) for e in lab] for j,lab in enumerate(labels)]
            for j,t in enumerate(texts):
                assertmap={i:(h,i==ev[-1]) for h,ev in enumerate(labels[j]) for i in ev}
                for i in range(1,len(t)):
                    if not(t[i-1].isalpha() and not t[i].isalpha()):continue
                    a=feat[i][j];header=i in assertmap
                    if header:
                        h,last=assertmap[i];ref=clean[j][h] if last else 0.
                        # Block stray loads and samples substantially stronger than a clean assertion.
                        target=[float(mark!='Log'),float(mark!='Log' and a[-3]>ref+.08)]
                    else:target=[0.,0.]
                    xs.append(a);ys.append(target);weight.append(4. if header else 1.)
    return torch.stack(xs).clone(),torch.tensor(ys),torch.tensor(weight)
def fit(seed):
    torch.set_num_threads(1);x,y,w=collect(seed)
    x=x.clone();y=y.clone();w=w.clone();out={}
    for cue in (0,1):
        torch.manual_seed(seed);h=Fix(cue);opt=torch.optim.AdamW(h.parameters(),lr=.005);rng=np.random.default_rng(34631+seed)
        for i in range(600):
            ix=rng.integers(len(y),size=320);loss=(F.binary_cross_entropy_with_logits(h(x[ix]),y[ix],reduction='none')*(1+3*y[ix])*w[ix,None]).mean()
            opt.zero_grad();loss.backward();opt.step()
        torch.save(h.state_dict(),ROOT/f'residual-{seed}-{cue}.pt')
        for t in (.3,.5,.7,.9):
            with torch.no_grad():
                m=Residual(seed,cue,t);m.layer.fix.load_state_dict(h.state_dict());out[f'{cue}-{t}']={k:evaluate(m,read(PREV/'worlds.json')[:12],k) for k in ('Book','List','New tag','Log')}
    dump(f'residual-dev-{seed}.json',out)
def load_res(seed):
    cue,t=read(ROOT/'res-choice.json')['best'].split('-');m=Residual(seed,int(cue),float(t));m.layer.fix.load_state_dict(torch.load(ROOT/f'residual-{seed}-{cue}.pt',weights_only=True));return m.eval()
@torch.inference_mode()
def check(seed):
    torch.set_num_threads(1);ws=read(ROOT/'worlds.json');m=load_res(seed)
    out={k:evaluate(m,ws,k) for k in (*MARKS,'Case','Public record','Local note','New file','Local File')};out['freshC']=evaluate(m,third(),'Log')
    dump(f'residual-test-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(fit,SEEDS));ds=[read(ROOT/f'residual-dev-{s}.json') for s in SEEDS];scores={}
        for k in ds[0]:
            a=np.array([[d[k][m] for m in ('Book','List','New tag','Log')] for d in ds]).sum((0,2));scores[k]=[int(a[:,2].min()),int(a[:,1].min()),int(a[:,2].sum())]
        dump('res-choice.json',dict(best=max(scores,key=scores.get),scores=scores));list(ex.map(check,SEEDS))
