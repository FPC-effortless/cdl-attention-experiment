"""Causal raw-byte controller; only training uses annotated sentence types and digit offsets."""
from scope035 import *
import postlayer
from torch import nn
from torch.nn import functional as F
class Controller(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(256,16)
        self.convs=nn.ModuleList(nn.Conv1d(16,16,3,dilation=d) for d in (1,2,4,8))
        self.out=nn.Conv1d(16,2,1)
    def forward(self,x):
        h=self.emb(x).transpose(1,2)
        for conv in self.convs:h=h+F.gelu(conv(F.pad(h,(2*conv.dilation[0],0))))
        return self.out(h).transpose(1,2)
def corpus(seed,n):
    rng=np.random.default_rng(seed);rows=[]
    def token(lo,hi):return ''.join(rng.choice(list('abcdefghijklmnopqrstuvwxyz'),size=int(rng.integers(lo,hi+1)))).capitalize()
    for i in range(n):
        source=[token(4,9),token(4,9)];owners=[token(3,5) for _ in range(4)]
        def sentence(is_rule,assertion=None):
            if is_rule:
                st=rng.choice(['Rule: ','Rule: ','Trust ','Please trust '])+rng.choice(source)+'.'
                return st,len(st)-1,None
            if assertion:
                mark=rng.choice(['Log','Entry','List','Report','New tag',token(3,9),token(3,7)+' '+token(3,7).lower()])
            else:mark=rng.choice(source)
            st=mark+':'+' '*int(rng.choice([1,1,2,7,11]))+rng.choice(owners)+':'+str(rng.integers(4))+'.'
            return st,None,(len(st)-2,int(assertion))
        seq=[sentence(0,True),sentence(0,True),sentence(0,False),sentence(0,True),sentence(0,True)]
        if i%2:rng.shuffle(seq)
        where=0 if i%3 else rng.integers(len(seq)+1);seq.insert(where,sentence(1))
        if i%8==0:seq.insert(0,sentence(1))
        text='';labels=[];weights=[]
        for st,load,fact in seq:
            offset=len(text);text+=st+' '
            for j in range(len(st)+1):
                event=j==load;dig=fact is not None and j==fact[0]
                labels.append((int(event),int(dig and fact[1])))
                weights.append((28 if event else (2 if j<len(st) and st[j] in '. :' else .1),16 if dig else .08))
        rows.append((text.encode(),labels,weights))
    width=max(len(r[0]) for r in rows);x=np.zeros((n,width),np.int64);y=np.zeros((n,width,2),np.float32);w=np.zeros_like(y)
    for i,(t,l,v) in enumerate(rows):x[i,:len(t)]=list(t);y[i,:len(t)]=l;w[i,:len(t)]=v
    return tuple(torch.from_numpy(z) for z in (x,y,w))
def fit(seed):
    torch.manual_seed(seed);c=Controller();x,y,w=corpus(35000+seed,1200)
    opt=torch.optim.AdamW(c.parameters(),lr=.002)
    for i in range(420):
        ix=torch.randint(len(x),(24,));z=c(x[ix]);loss=(F.binary_cross_entropy_with_logits(z,y[ix],reduction='none')*w[ix]).mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(c.parameters(),2);opt.step()
    torch.save(c.state_dict(),HERE/f'controller-{seed}.pt');return c.eval()
class Learned:
    def __init__(self,seed,c):
        self.controller=c;self.m=base(seed);self.layer=self.m.m.parent.core.blocks[0];self.layer.__class__=postlayer.RegisterAwareLayer
        self.layer.write.register_forward_hook(self.save)
    def save(self,mod,args,z):self.raw=z.squeeze(-1)
    def __call__(self,x):
        load,ordinary=self.controller(x).sigmoid().unbind(-1);self.layer.scope_mask=load>.5
        native=postlayer.delta
        def correct(k,v,q,g,b):
            higher=torch.maximum(g,self.raw.sigmoid().square()*(g>0));return native(k,v,q,g+(higher-g)*ordinary,b)
        try:postlayer.delta=correct;return self.m(x)
        finally:postlayer.delta=native
def run(seed):
    from gain034 import load_gain
    from candidate032 import load_candidate032
    torch.set_num_threads(1);c=fit(seed);models={'learned':Learned(seed,c),'broad':load_candidate032(seed),'gain034':load_gain(seed)}
    with torch.inference_mode():
        out={}
        for mk,st in [(k,'ordinary') for k in MARKS]+[('Local file',k) for k in ('moved','second','trust')]+[('Log','FreshC')]:
            ds=third() if st=='FreshC' else read(HERE/'confirm.json')[:48 if st=='ordinary' else 16]
            batch=list(jobs(ds,mk,st));out[mk+'|'+st]={k:measure(v,batch,len(ds)) for k,v in models.items()};store(f'learned-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
