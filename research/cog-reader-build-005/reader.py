"""Native COG and matched GQA document readers. Full-backbone supervision on Quoref."""
import argparse, hashlib, json, math, random, time, zipfile
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer
from model import Config, Model, fit, count, SCHEDULES

N=192
STRIDE=96
MAXLEN=24
QUOREF_SHA="aacde0863c04ba6e9ab46995ea844a5b0c6cea58a77ab6fd86a128e33a3ad8fb"
TOKENIZER_SHA="7549fd374e59e7bf8ca80083ee1bbb4f275473c20fb10813da3f114fdb887943"
def sha(b): return hashlib.sha256(b).hexdigest()
def confirm(ok, msg):
    if not ok: raise ValueError(msg)

class Reader(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.core=Model(config)
        d=config.d
        self.head=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,2))
    def features(self,x):
        h=self.core.emb(x)
        for layer in self.core.layers: h,_=layer(h)
        return self.core.norm(h)
    def forward(self,ids,rev,valid):
        # Both directions receive the same question prefix. Weights are shared.
        h=self.features(torch.cat((ids,ids.gather(1,rev)),0))
        a,b=h.chunk(2,0)
        b=b.gather(1,rev[:,:,None].expand_as(b))
        h=torch.cat((a,b),-1)
        mask=valid.clone(); mask[:,0]=False
        pool=(h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        h=torch.cat((pool[:,None],h[:,1:]),1)
        return self.head(h).float().masked_fill(~valid[:,:,None],-1e9)

def pieces(tok,question,context):
    eos=tok.token_to_id('<eos>')
    pre=[eos]+tok.encode(question,add_special_tokens=False).ids[:62]+[eos]
    ce=tok.encode(context,add_special_tokens=False)
    w=N-len(pre)
    for base in range(0,len(ce.ids),STRIDE):
        tail=ce.ids[base:base+w]
        offsets=ce.offsets[base:base+w]
        e=len(pre)+len(tail)
        yield (pre+tail+[eos]*(N-e),list(range(len(pre)))+list(range(e-1,len(pre)-1,-1))+list(range(e,N)),len(pre),e,offsets)
        if base+w>=len(ce.ids): break

def packed(rows,device):
    ids,rev,l,h,_=zip(*rows)
    y=torch.tensor(ids,device=device)
    q=torch.arange(N,device=device)
    valid=(q[None]>=torch.tensor(l,device=device)[:,None])&(q[None]<torch.tensor(h,device=device)[:,None])
    valid[:,0]=True
    return y,torch.tensor(rev,device=device),valid

def split(archive,name):
    with zipfile.ZipFile(archive) as z:
        b=z.read(next(n for n in z.namelist() if n.endswith(f'/quoref-{name}-v0.1.json')))
    return json.loads(b)['data']

def train_rows(data,tok):
    rows=[]; skipped=0
    for doc in data:
        for par in doc['paragraphs']:
            ctx=par['context']
            for qa in par['qas']:
                # Single-answer targets only. Do not reinterpret multispan annotations as aliases.
                if len(qa['answers'])!=1: continue
                a=qa['answers'][0]; s=a['answer_start']; end=s+len(a['text']); pos=[]; null=[]
                if ctx[s:end]!=a['text']:
                    skipped+=1; continue
                for w in pieces(tok,qa['question'],ctx):
                    ix=[i for i,(lo,hi) in enumerate(w[-1]) if hi>lo and hi>s and lo<end]
                    if ix and ix[-1]-ix[0]<MAXLEN and w[-1][ix[0]][0]<=s and w[-1][ix[-1]][1]>=end:
                        if ctx[w[-1][ix[0]][0]:w[-1][ix[-1]][1]].strip()==a['text'].strip():
                            pos.append((w,w[2]+ix[0],w[2]+ix[-1]))
                    elif a['text'].casefold() not in ctx[w[-1][0][0]:w[-1][-1][1]].casefold():
                        null.append((w,0,0))
                if pos: rows.append((qa['id'],pos,null))
                else: skipped+=1
    return rows,skipped

def checkpoint(path,model,tok,info):
    tmp=path.with_suffix('.tmp')
    torch.save({'config':model.core.c.__dict__,'reader':model.state_dict(),'tokenizer':tok,'run':info},tmp)
    tmp.replace(path)

def train(a):
    confirm(a.smoke or torch.cuda.is_available(),'CUDA required for research training')
    confirm(sha(a.data.read_bytes())==QUOREF_SHA,'incorrect archive')
    tok_raw=a.tokenizer.read_text()
    confirm(sha(tok_raw.encode())==TOKENIZER_SHA,'incorrect tokenizer')
    tok=Tokenizer.from_str(tok_raw); data=split(a.data,'train')
    # A small authentic input sample in smoke mode; official development is never used for fitting.
    rows,skip=train_rows(data[:8] if a.smoke else data,tok)
    a.out.mkdir(parents=True,exist_ok=True)
    dev='cpu' if a.smoke else 'cuda'
    torch.set_num_threads(2)
    kwargs={'device_type':dev,'enabled':dev=='cuda' and torch.cuda.is_bf16_supported(),'dtype':torch.bfloat16}
    for arm in a.arms:
        path=a.out/f'{arm}-{a.seed}.pt'
        confirm(not path.exists(),f'already exists: {path}')
        config,_=fit(1700000,96,arm)
        torch.manual_seed(a.seed)
        m=Reader(config)
        if a.matched_core_dir:
            src=a.matched_core_dir/f"{arm}-{a.seed}.pt"
            ck=torch.load(src,map_location="cpu",weights_only=True)
            confirm(ck["config"]==config.__dict__ and ck["run"]["arm"]==arm and not ck["run"]["smoke"],"invalid matched pretrain checkpoint")
            m.core.load_state_dict(ck["model"])
        elif a.warm_core:
            confirm(len(a.arms)==1 and arm=='free','warm start is separate, not the matched comparison')
            ck=torch.load(a.warm_core,map_location='cpu',weights_only=True)
            confirm(ck['config']==config.__dict__,'warm-start config mismatch')
            m.core.load_state_dict(ck['model'])
        m.to(dev)
        opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=.01)
        rng=random.Random(a.seed); receipt=hashlib.sha256(); now=time.monotonic(); order=[]
        info=dict(seed=a.seed,arm=arm,schedule=SCHEDULES[arm],params=count(m),n_eligible=len(rows),n_skipped=skip,device=(torch.cuda.get_device_name() if dev=='cuda' else dev),smoke=a.smoke,lr=a.lr,batch=a.batch,phase='matched-pretrained' if a.matched_core_dir else ('warm-transfer' if a.warm_core else 'matched-scratch'),pretrain_sha256=sha(src.read_bytes()) if a.matched_core_dir else None,warm_core_sha=sha(a.warm_core.read_bytes()) if a.warm_core else None)
        steps=1 if a.smoke else a.steps
        for i in range(1,steps+1):
            x=[]; target=[]
            for b in range(a.batch):
                if not order: order=rng.sample(range(len(rows)),len(rows))
                j=order.pop(); q,ps,ns=rows[j]
                use_null=bool(ns) and rng.random()<.20
                bank=ns if use_null else ps
                k=rng.randrange(len(bank)); w,start,end=bank[k]
                x.append(w); target.append((start,end))
                receipt.update(f'{q}:{int(use_null)}:{k}\n'.encode())
            y=torch.tensor(target,device=dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(**kwargs):
                z=m(*packed(x,dev))
                loss=(F.cross_entropy(z[:,:,0],y[:,0])+F.cross_entropy(z[:,:,1],y[:,1]))/2
            loss.backward()
            g=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if i==1 or i%100==0 or i==steps:
                print(json.dumps(dict(arm=arm,step=i,loss=float(loss.detach()),grad=float(g))),flush=True)
            # Extend training only by an explicit new run; the first receipt distinguishes a launched fit from staging.
            if i==1:
                (a.out/f'{arm}-{a.seed}.started.json').write_text(json.dumps(dict(info,step=i)))
        checkpoint(path,m,tok_raw,dict(info,steps=steps,draws=receipt.hexdigest(),seconds=time.monotonic()-now))
        print(path,flush=True)

def load(path,device,smoke=False):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    confirm(smoke or not ck['run']['smoke'],'smoke checkpoints are not trained readers')
    m=Reader(Config(**ck['config']))
    m.load_state_dict(ck['reader'])
    return m.to(device).eval(),Tokenizer.from_str(ck['tokenizer'])

@torch.inference_mode()
def predict(m,tok,q,c,device,batch=24):
    windows=list(pieces(tok,q,c)); best=None
    for k in range(0,len(windows),batch):
        w=windows[k:k+batch]
        x,rev,v=packed(w,device)
        z=m(x,rev,v)
        v[:,0]=False
        p=torch.arange(N,device=device); off=p[None,:]-p[:,None]
        score=(z[...,0,None]+z[:,None,:,1]).masked_fill(~(v[:,:,None]&v[:,None,:]&(off>=0)&(off<MAXLEN)),-torch.inf)
        value,idx=score.flatten(1).max(1)
        for row,j,s in zip(w,idx.tolist(),(value-z[:,0,:].sum(-1)).tolist(),strict=True):
            i,e=divmod(j,N); offsets=row[-1]
            lo=offsets[i-row[2]][0]; hi=offsets[e-row[2]][1]
            if best is None or s>best[0]: best=(s,lo,hi)
    if best is None: return dict(answer=None,start=None,end=None,windows=0)
    s,lo,hi=best
    return dict(answer=c[lo:hi],start=lo,end=hi,windows=len(windows),score=s)

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    t=sub.add_parser('train')
    for n in ('data','tokenizer','out'): t.add_argument(n,type=Path)
    t.add_argument('--arms',choices=('free','gqa'),nargs='+',default=['free','gqa'])
    t.add_argument('--matched-core-dir',type=Path); t.add_argument('--warm-core',type=Path); t.add_argument('--smoke',action='store_true')
    t.add_argument('--seed',type=int,default=17);t.add_argument('--steps',type=int,default=2400)
    t.add_argument('--batch',type=int,default=16);t.add_argument('--lr',type=float,default=3e-4)
    i=sub.add_parser('answer');i.add_argument('checkpoint',type=Path);i.add_argument('document',type=Path);i.add_argument('question')
    i.add_argument('--device',default='cpu');i.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.cmd=='train': train(a)
    else:
        torch.set_num_threads(2)
        m,t=load(a.checkpoint,a.device,a.smoke)
        print(json.dumps(predict(m,t,a.question,a.document.read_text(),a.device),ensure_ascii=False))
if __name__=='__main__': main()
