"""A learned clause-scoped register and sampling policy. Training labels are not inference inputs."""
from pathlib import Path
import sys,json,re,itertools,time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'cog-endpoint-distill-033'
sys.path.insert(0,str(PREV))
from checkpoint033 import load_checkpoint
from fit033 import SEEDS,torch,F,np,nn,s,make_rows,change,evaluate,third,training,words
from framelayer import FrameLayer
MARKS=('Log','Note','Memo','New fact','Item','Desk','Local file')
def read(p):return json.loads(p.read_text())
def dump(name,obj):(ROOT/name).write_text(json.dumps(obj,separators=(',',':')))
@lru_cache(None)
def panel():return read(PREV/'third-panel.json')
def base(seed):return load_checkpoint(PREV/f'COG033-{seed}.pt')
def frame(x,prev=None):
    # Reset at sentence punctuation. Count earlier words and colons; retain the first word's
    # rolling byte hash through the sentence as a learned cue, without parsing a directive name.
    n,t=x.shape;device=x.device
    init=torch.zeros(n,5,dtype=torch.long,device=device) if prev is None else prev
    count,col,h,was,first=init.unbind(-1);rows=[]
    for c in x.unbind(1):
        alpha=((c>=65)&(c<=90))|((c>=97)&(c<=122))
        start=alpha&~was.bool()
        count=(count+start.long()).clamp(max=6)
        h=torch.where(alpha&(count==1),(h*11+c)%47,h)
        first=torch.where((~alpha)&was.bool()&(count==1),h+1,first)
        rows.append(torch.cat((F.one_hot(count,7),F.one_hot(col,4),F.one_hot(first,48),
                               torch.stack((c==58,c==46,c==32,c==63),1)),1))
        reset=(c==46)|(c==33)|(c==63)|(c==10)
        count=count.masked_fill(reset,0);col=(col+(c==58)).clamp(max=3).masked_fill(reset,0)
        h=h.masked_fill(reset,0);first=first.masked_fill(reset,0);was=alpha.long()
    return torch.stack(rows,1).float(),torch.stack((count,col,h,was,first),1)
class Policy(nn.Module):
    def __init__(self,cue):
        super().__init__();self.cue=cue;self.net=nn.Sequential(nn.Linear(66 if cue else 18,24),nn.Tanh(),nn.Linear(24,2))
    def forward(self,x):
        return self.net(x if self.cue else torch.cat((x[...,:11],x[...,59:]),-1))
class FrameModel(nn.Module):
    def __init__(self,seed,cue,coupled):
        super().__init__();self.core=base(seed).m;l=self.core.parent.core.blocks[0]
        l.__class__=FrameLayer;del l.guard_head;l.policy=Policy(cue);l.threshold=.5;l.coupled=coupled;l.collect=False
    @property
    def layer(self):return self.core.parent.core.blocks[0]
    def forward(self,x,state=None,carry=False):
        self.layer.frame,h=frame(x,None if state is None else state[1])
        z=self.core(x,state=None if state is None else state[0],carry=carry)
        return (z[0],(z[1],h)) if carry else z
@torch.no_grad()
def examples(seed):
    m=FrameModel(seed,False,False);l=m.layer;l.collect=True;l.threshold=2.
    xs=[];ys=[];groups=[]
    rng=np.random.default_rng(seed+34002)
    for step,(w,n,*_) in enumerate(training(seed+3400)[:128]):
        src=step%2;p=words(rng,int(rng.choice((4,6,7,9))),str(rng.choice(('first','last','middle','wide'))))
        novel=words(rng,int(rng.integers(3,7)),'wide')[0]
        if novel in MARKS:novel='Other'
        mk=(list(MARKS)+['Record','bare',novel,'Old '+novel.lower()])[step%11]
        texts=[change(make_rows(w,n,p,src,'match','near' if step%3==0 else 'far')[j][0],mk) for j in (0,4)]
        l.samples=[];m(s.old.ids(texts))
        for ix,feat in l.samples:
            for j,t in enumerate(texts):
                if not(t[ix-1].isalpha() and not t[ix].isalpha()):continue
                rule=t.index('.',t.index('Rule: '));revision=t.index(p[src]+':')+len(p[src])
                headers=list(re.finditer(re.escape(mk)+':',t)) if mk!='bare' else []
                on=any(r.start()<ix<r.end() for r in headers)
                # Distinguish stray loads (any non-rule position) from comparator samples
                # on assertion headers; never veto the legitimate revision comparison label.
                xs.append(feat[j]);ys.append([ix!=rule,on and ix!=revision,ix==rule,ix==revision]);groups.append(mk)
    return torch.stack(xs),torch.tensor(ys).float(),np.array(groups)
def fit(seed):
    torch.set_num_threads(1);X,Y,groups=examples(seed);ds={}
    for hold in (*MARKS,'ALL'):
        idx=np.flatnonzero(groups!=hold)
        for cue,coupled in itertools.product((0,1),(0,1)):
            torch.manual_seed(seed);h=Policy(cue);opt=torch.optim.AdamW(h.parameters(),lr=.008);rng=np.random.default_rng(seed+34008)
            for step in range(240):
                ix=rng.choice(idx,256);x,y=X[ix],Y[ix];pred=h(x)
                w=torch.stack((1+18*y[:,2],1+2*y[:,1]+10*y[:,3]),1)
                loss=(F.binary_cross_entropy_with_logits(pred,y[:,:2],reduction='none')*w).mean()
                opt.zero_grad();loss.backward();opt.step()
            tag=f'{cue}{coupled}';torch.save(h.state_dict(),ROOT/f'{seed}-{hold}-{tag}.pt')
            with torch.no_grad():
                m=FrameModel(seed,cue,coupled);m.layer.policy.load_state_dict(h.state_dict())
                # Same development evaluation for every fold; no held-out name enters selection.
                dev=read(PREV/'worlds.json')[:8]
                ds.setdefault(hold,{})[tag]={k:evaluate(m,dev,k) for k in ('Record','Unit')}
        dump(f'dev-{seed}.json',ds)
def choose():
    ds=[read(ROOT/f'dev-{s}.json') for s in SEEDS];result={}
    for hold in (*MARKS,'ALL'):
        scores={}
        for tag in ds[0][hold]:
            a=np.array([[d[hold][tag][k] for k in ('Record','Unit')] for d in ds]).sum((0,2))
            scores[tag]=[int(a[:,2].min()),int(a[:,1].min()),int(a[:,2].sum())]
        result[hold]=max(scores,key=scores.get)
    return result
def loaded(seed,hold,tag):
    m=FrameModel(seed,*map(int,tag));m.layer.policy.load_state_dict(torch.load(ROOT/f'{seed}-{hold}-{tag}.pt',weights_only=True));return m.eval()
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(fit,SEEDS))
    dump('choice.json',choose())
