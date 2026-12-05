import json,math,re,random,sys,collections,pathlib,time
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
ROOT=pathlib.Path(__file__).parent
torch.set_num_threads(2)
def data():
    a={s:[] for s in ('train','dev','test')}
    hashes={}
    for f in ('train','test'):
        for x in pq.read_table(ROOT/'data'/f'{f}.parquet').to_pylist():
            words=x['sentence'].lower().split()
            i=x['pred_token']-1
            assert 0<=i<len(words)
            a[x['split']].append((words,i,x['label'],x['sentence_id'],x['pred_lemma'].lower()))
    sets={s:{tuple(x[0]) for x in v} for s,v in a.items()}
    original={s:len(v) for s,v in a.items()}
    a['train']=[x for x in a['train'] if tuple(x[0]) not in sets['dev']|sets['test']]
    a['dev']=[x for x in a['dev'] if tuple(x[0]) not in sets['test']]
    for s in a:
        assert len({(x[3],x[1]) for x in a[s]})==len(a[s])
        assert len({x[0][x[1]] for x in a[s]})>100
    counts=collections.Counter(w for x in a['train'] for w in x[0])
    ids={w:i for i,w in enumerate(sorted(w for w,c in counts.items() if c>=2),2)}
    enc=lambda x: ([ids.get(w,1) for w in x[0]],*x[1:])
    return a,{s:[enc(x) for x in v] for s,v in a.items()},len(ids)+2,original
def collate(xs):
    seq,ids,y,_,_=zip(*xs)
    arr=np.zeros((len(seq),max(map(len,seq))),dtype=np.int64)
    for i,x in enumerate(seq):arr[i,:len(x)]=x
    return torch.from_numpy(arr),torch.tensor(ids),torch.tensor(y)
def stats(gold,pred,rows):
    gold=np.asarray(gold);pred=np.asarray(pred)
    bacc=float(np.mean([np.mean(pred[gold==i]==i) for i in (0,1)]))
    f1=float(np.mean([2*((pred==i)&(gold==i)).sum()/((pred==i).sum()+(gold==i).sum()) for i in (0,1)]))
    group=collections.defaultdict(list)
    for i,r in enumerate(rows):group[r[3]].append(i)
    mixed=[ix for ix in group.values() if set(gold[ix])=={0,1}]
    return dict(n=len(rows),accuracy=float((gold==pred).mean()),balanced_accuracy=bacc,macro_f1=f1,
                false_confirmed=int(((pred==1)&(gold==0)).sum()),nonconfirmed=int((gold==0).sum()),
                mixed_exact=sum(bool((pred[ix]==gold[ix]).all()) for ix in mixed),mixed_n=len(mixed))
class Model(nn.Module):
    def __init__(self,n,length,kind,w=40):
        super().__init__();self.kind=kind
        self.vocab=nn.Embedding(n,w,padding_idx=0)
        self.pos=nn.Embedding(length,w)
        self.target=nn.Embedding(2,w)
        if kind=='local':
            self.first=nn.Conv1d(w,w,3,padding=1)
            self.second=nn.Conv1d(w,w,3,padding=1)
        else:
            self.mix=nn.MultiheadAttention(w,4,batch_first=True)
            self.ff=nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,w))
        self.n1=nn.LayerNorm(w);self.n2=nn.LayerNorm(w)
        self.out=nn.Linear(w,2)
    def forward(self,t,i):
        p=torch.arange(t.size(1),device=t.device);mask=t.ne(0)
        x=(self.vocab(t)+self.pos(p)+self.target((p[None,:]==i[:,None]).long()))*mask[:,:,None]
        if self.kind=='local':
            f=self.first(x.transpose(1,2)).transpose(1,2)
            h=self.n1(x+F.gelu(f))*mask[:,:,None]
            f=self.second(h.transpose(1,2)).transpose(1,2)
            h=self.n2(h+F.gelu(f))
        else:
            f=self.mix(x,x,x,key_padding_mask=~mask,need_weights=False)[0]
            h=self.n1(x+f);h=self.n2(h+self.ff(h))
        return self.out(h[torch.arange(len(i),device=i.device),i])
def run():
    raw,d,n,original=data()
    dev=sys.argv[1] if len(sys.argv)>1 else ('cuda' if torch.cuda.is_available() else 'cpu')
    rows=[];ev={s:DataLoader(d[s],batch_size=128,collate_fn=collate) for s in ('dev','test')}
    maxlen=max(len(x[0]) for v in raw.values() for x in v)
    ys={s:[x[2] for x in v] for s,v in d.items()}
    majority=collections.Counter(ys['train']).most_common(1)[0][0]
    target=collections.defaultdict(collections.Counter)
    for _,_,y,_,lemma in raw['train']:target[lemma][y]+=1
    bases={'majority':stats(ys['test'],[majority]*len(d['test']),d['test']),
           'lemma':stats(ys['test'],[int(target[x[4]][1]>=target[x[4]][0]) if target[x[4]] else majority for x in raw['test']],d['test'])}
    @torch.no_grad()
    def predict(m,s):
        m.eval();return [int(z) for t,i,_ in ev[s] for z in m(t.to(dev),i.to(dev)).argmax(-1).cpu()]
    print(json.dumps(dict(device=dev,train=len(d['train']),dev=len(d['dev']),test=len(d['test']),baselines=bases)),flush=True)
    for seed in (107,113,127):
        for kind in ('local','attention'):
            torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+1)
            tr=DataLoader(d['train'],batch_size=128,shuffle=True,generator=g,collate_fn=collate)
            m=Model(n,maxlen,kind).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
            best=(-1.,0,None); history=[]; ts=time.time()
            for epoch in range(1,7):
                m.train()
                for t,i,y in tr:
                    opt.zero_grad(set_to_none=True);z=m(t.to(dev),i.to(dev))
                    F.cross_entropy(z,y.to(dev)).backward();opt.step()
                v=stats(ys['dev'],predict(m,'dev'),d['dev']);history.append(v)
                if v['balanced_accuracy']>best[0]:best=(v['balanced_accuracy'],epoch,{k:v.detach().cpu().clone() for k,v in m.state_dict().items()})
            m.load_state_dict(best[2]);p=predict(m,'test')
            row=dict(arm=kind,seed=seed,params=sum(x.numel() for x in m.parameters()),best_epoch=best[1],dev=history,test=stats(ys['test'],p,d['test']),predictions=p,seconds=time.time()-ts)
            rows.append(row)
            print(json.dumps({k:row[k] for k in ('arm','seed','params','best_epoch','test','seconds')}),flush=True)
            result=dict(protocol='real-factuality-001',device=dev,torch=torch.__version__,original_counts=original,
                        used_counts={s:len(v) for s,v in d.items()},alignment='predicate token field is one-based',
                        benchmark_revision='1b72dac1654e5391d222c658bd82293246eef6a1',
                        baselines=bases,test_predicate_ids=[[r[3],r[1]+1] for r in d['test']],rows=rows)
            (ROOT/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':run()
