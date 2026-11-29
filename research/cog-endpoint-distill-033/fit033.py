"""Matched positive endpoint supervision, surgical negatives and Log-policy distillation."""
from pathlib import Path
import sys,json,re,itertools
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cog-marker-transfer-032'))
from marker032 import SEEDS,np,torch,F,s,training,words,make_rows,change,model,evaluate,third
from full032 import fresh
from selective032 import independent
nn=torch.nn
class Head(nn.Module):
    def __init__(self,recurrent):
        super().__init__();self.recurrent=recurrent
        self.embed=nn.Linear(128,24)
        if recurrent:self.cell=nn.GRU(24,24,batch_first=True)
        self.out=nn.Linear(24,2)
    def forward(self,x,state=None):
        h=self.embed(x).tanh()
        if self.recurrent:h,state=self.cell(h,state)
        return self.out(h),state
class Candidate(nn.Module):
    def __init__(self,parent,head):
        super().__init__();self.parent_model=parent;self.head=head
        l=parent.parent.core.blocks[0]
        def load(mod,args,z):
            self.caps,self.next_state=head(args[0],self.prev)
            return torch.minimum(z,self.caps[...,0:1])
        l.load_key.register_forward_hook(load)
        l.sample_match.register_forward_hook(lambda mod,args,z:torch.minimum(z,self.caps[...,1:2]))
    def forward(self,x,state=None,carry=False):
        self.prev=None if state is None else state[1]
        z=self.parent_model(x,state=None if state is None else state[0],carry=carry)
        return (z[0],(z[1],self.next_state)) if carry else z

def canonical(seed,records=128):
    m=model(seed);l=m.parent.core.blocks[0];h=[];raw=[];sample=[]
    hooks=[l.load_key.register_forward_hook(lambda mod,args,z:(h.append(args[0]),raw.append(z),None)[-1]),l.sample_match.register_forward_hook(lambda mod,args,z:sample.append(z))]
    xs=[];teachers=[];roles=[];weights=[];asserts=[];anchors=[]
    rng=np.random.default_rng(33301+seed)
    for i,(w,n,*_) in enumerate(training(seed+3300)[:records]):
        p=words(rng,int(rng.choice([4,5,6,7,8,9])),str(rng.choice(['first','middle','last','wide'])))
        novel=words(rng,int(rng.integers(2,8)),'wide')[0]
        if novel in ('Log','Note','Memo','Tag','List','Ink'):novel='Book'
        tag=str(rng.choice(['Book','Entry','Record','Map','bare',novel,'Fresh '+novel]))
        src=i%2;pos='near' if i%3==0 else 'far'
        for mark in ('Log',tag):
            texts=[change(make_rows(w,n,p,src,'match',pos)[j][0],mark) for j in (0,4)]
            m(s.old.ids(texts));ctx=h.pop();teacher=torch.cat((raw.pop(),sample.pop()),-1).clamp(-18,18)
            for t,c,pol in zip(texts,ctx,teacher):
                ei=[j for j in range(1,len(t)) if t[j-1].isalpha() and not t[j].isalpha()]
                role=torch.zeros_like(pol);role[t.index('.',t.index('Rule: ')),0]=1;role[t.index(p[src]+':')+len(p[src]),1]=1
                wgt=torch.zeros(len(t));wgt[ei]=1
                ass=torch.zeros(len(t));ix=[a.end()-1 for a in re.finditer(re.escape(mark)+':',t)] if mark!='bare' else []
                ass[ix]=1
                xs.append(c);teachers.append(pol);roles.append(role);weights.append(wgt);asserts.append(ass);anchors.append(mark=='Log')
    for h in hooks:h.remove()
    pad=nn.utils.rnn.pad_sequence
    return [pad(x,batch_first=True) for x in (xs,teachers,roles,weights,asserts)]+[torch.tensor(anchors)]
ARMS=list(itertools.product((0,1),('role','surgical'),(0,1,4)))
def name(a):return '-'.join(map(str,a))
def fit(seed):
    torch.set_num_threads(1)
    with torch.no_grad():X,Z,Y,W,A,L=canonical(seed)
    scores={}
    for a in ARMS:
        rec,objective,anchor=a;torch.manual_seed(seed);head=Head(rec);opt=torch.optim.AdamW(head.parameters(),lr=.003)
        rng=np.random.default_rng(seed+33557);m=Candidate(model(seed),head)
        for i in range(240):
            inds=rng.integers(len(X),size=24);x,z,y,w,ass,log=[d[inds] for d in (X,Z,Y,W,A,L)]
            logits,_=head(x);cap=torch.minimum(z,logits)
            # Positive role labels on novel inputs, and an explicit no-sample/no-load target on ordinary marker boundaries.
            target=y if objective=='role' else torch.where(ass[...,None]>0,torch.zeros_like(y),torch.maximum(z.sigmoid(),y))
            endpoint=F.binary_cross_entropy_with_logits(logits,target,reduction='none') if objective=='role' else F.binary_cross_entropy_with_logits(cap,target,reduction='none')
            # Preserve incumbent probabilities at every original-grammar endpoint; equal code and learning rate across arms.
            keep=F.binary_cross_entropy_with_logits(cap,z.sigmoid(),reduction='none')
            loss=(w[...,None]*torch.where(log[:,None,None],anchor*keep,endpoint*(1+3*y+ass[...,None]))).sum()/w.sum().clamp_min(1)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(head.parameters(),1);opt.step()
        tag=name(a);torch.save(head.state_dict(),ROOT/f'{seed}-{tag}.pt')
        with torch.no_grad():scores[tag]={k:evaluate(m,dev(),k) for k in ('Log','List','Ink','New tag')}
    dump(f'dev-{seed}.json',scores)
def dump(n,d):(ROOT/n).write_text(json.dumps(d,separators=(',',':')))
@lru_cache(None)
def dev():return fresh()[:12]
def load(seed,tag):
    h=Head(int(tag.split('-')[0]));h.load_state_dict(torch.load(ROOT/f'{seed}-{tag}.pt',weights_only=True));return Candidate(model(seed),h).eval()
def selection():
    files=[json.loads((ROOT/f'dev-{s}.json').read_text()) for s in SEEDS]
    base=np.array([json.loads((ROOT/f'devbase-{s}.json').read_text())['Log'] for s in SEEDS]).sum((0,1))
    ranks={}
    for tag in files[0]:
        a=np.array([[d[tag][k] for k in ('Log','List','Ink','New tag')] for d in files]).sum((0,2))
        ranks[tag]=[int(a[0,1]>=base[1] and a[0,2]>=base[2]),int(a[1:,1].min()),int(a[:,2].sum()),int(a[0,1])]
    return max(ranks,key=ranks.get),ranks
@torch.inference_mode()
def base(seed):
    torch.set_num_threads(1);dump(f'devbase-{seed}.json',{'Log':evaluate(model(seed),dev(),'Log')})
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(base,SEEDS));list(ex.map(fit,SEEDS))
    win,r=selection();dump('choice.json',dict(best=win,ranks=r))
