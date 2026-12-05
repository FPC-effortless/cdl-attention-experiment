"""GPU-only paired COG-JEPA training. CPU forward/backward checks are not fits."""
import argparse, copy, hashlib, json, math, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from model import Model, fit, count, SCHEDULES
SEEDS=(17,29,43)
ARMS={'main':(0.,0.),'future_tokens':(.25,0.),'future_latent':(0.,.25)}
CONTEXT,TARGET,B,STEPS=160,32,16,1200
EMA=.996
def sha(b):return hashlib.sha256(b).hexdigest()
def hash_model(m):
    return sha(b''.join(t.detach().cpu().contiguous().numpy().tobytes() for t in m.state_dict().values()))
def features(m,x):
    h=m.emb(x)
    for layer in m.layers:h,_=layer(h)
    return m.norm(h)
def read_tokens(path, audit):
    b=path.read_bytes(); assert sha(b)==json.loads(audit.read_text())['local_training_sha256']
    docs=[json.loads(x) for x in b.splitlines()]
    tok=Tokenizer(models.BPE(unk_token='<unk>'));tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);tok.decoder=decoders.ByteLevel()
    tok.train_from_iterator((r['text'] for r in docs if r['fold']=='train'),trainers.BpeTrainer(vocab_size=4096,special_tokens=['<unk>','<eos>'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False))
    assert tok.get_vocab_size()==4096
    rows={f:[] for f in ['train','dev']}
    for r in docs:
        ids=tok.encode(r['text'],add_special_tokens=False).ids
        if len(ids)>=CONTEXT+TARGET+1:rows[r['fold']].append(torch.tensor(ids,dtype=torch.long))
    return tok,rows
def draws(rows, seed, steps):
    rng=torch.Generator().manual_seed(seed+149); h=hashlib.sha256(); out=[]
    for _ in range(steps):
        part=[]; pos=[]
        for i in torch.randint(len(rows),(B,),generator=rng).tolist():
            j=int(torch.randint(len(rows[i])-CONTEXT-TARGET,(1,),generator=rng))
            part.append(rows[i][j:j+CONTEXT+1+TARGET]);pos.append((i,j))
        h.update(json.dumps(pos).encode());out.append(torch.stack(part))
    return out,h.hexdigest()
class Study(nn.Module):
    def __init__(self,conf):
        super().__init__(); self.core=Model(conf)
        self.predict=nn.Sequential(nn.Linear(conf.d,2*conf.d),nn.GELU(),nn.Linear(2*conf.d,conf.d))
        self.tokens=nn.Linear(conf.d,conf.vocab)
        self.target=copy.deepcopy(self.core).requires_grad_(False).eval()
    def losses(self,data):
        ctx=data[:,:CONTEXT]; nex=data[:,1:CONTEXT+1]; target=data[:,CONTEXT+1:]
        h=features(self.core,ctx)
        logits=F.linear(h,self.core.emb.weight)
        main=F.cross_entropy(logits.flatten(0,1).float(),nex.flatten())
        pred=self.predict(h[:,-1])
        aux_log=F.log_softmax(self.tokens(pred).float(),dim=-1)
        tok=-aux_log.gather(-1,target).mean()
        with torch.no_grad():
            t=features(self.target,target).float().mean(1)
            unit=F.normalize(t,dim=-1)
        cos=1-F.cosine_similarity(pred.float(),unit,dim=-1).mean()
        return main,tok,cos,unit.std(0,unbiased=False).mean()
    @torch.no_grad()
    def ema(self):
        for x,y in zip(self.target.parameters(),self.core.parameters()):x.lerp_(y,1-EMA)
def training(rows,dev,conf,seed,arm,out,bf16):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    d,ids=draws(rows,seed,STEPS); dd,did=draws(dev,203,24)
    s=Study(conf).cuda();opt=torch.optim.AdamW([p for p in s.parameters() if p.requires_grad],lr=3e-4)
    initial=hash_model(s.core); a,b=ARMS[arm]; seen=[]; started=time.monotonic()
    for i,x in enumerate(d,1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf16):
            m,u,l,v=s.losses(x.cuda())
            total=m+a*u+b*l
        if not torch.isfinite(total):raise RuntimeError('nonfinite')
        total.backward()
        g=torch.nn.utils.clip_grad_norm_(s.parameters(),1.,error_if_nonfinite=True)
        opt.step();s.ema()
        if i==1 or i%40==0:
            entry=dict(step=i,main=float(m.detach()),token=float(u.detach()),latent=float(l.detach()),target_std=float(v),grad=float(g))
            seen.append(entry)
            if i==1 or i%200==0:
                print("OPTIMIZER_STEP",seed,arm,i,"main",entry["main"],flush=True)
    torch.cuda.synchronize(); sec=time.monotonic()-started
    with torch.inference_mode():
        vals=[list(map(float,s.losses(x.cuda()))) for x in dd]
    f=out/f'core-{seed}-{arm}.pt';torch.save({'model':s.core.cpu().state_dict(),'config':conf.__dict__},f)
    return dict(arm=arm,seed=seed,steps=STEPS,matched_draws=ids,matched_dev=did,initial=initial,deploy_params=count(s.core),train_seconds=sec,checkpoint=f.name,checkpoint_sha256=sha(f.read_bytes()),weights_only_training_components_excluded=True,dev_mean=[sum(v[i] for v in vals)/len(vals) for i in range(4)],trace=seen)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('corpus',type=Path);ap.add_argument('audit',type=Path);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--preflight',action='store_true');a=ap.parse_args()
    torch.set_num_threads(2);tok,ds=read_tokens(a.corpus,a.audit);a.out.mkdir(exist_ok=True,parents=True)
    tok.save(str(a.out/'tokenizer.json')); conf,n=fit(1700000,96,'free')
    assert set(SCHEDULES[conf.arm])<=set('CMU')
    counts={k:{'documents':len(v),'tokens':sum(len(x) for x in v)} for k,v in ds.items()}
    info=dict(architecture=SCHEDULES[conf.arm],vocab=conf.vocab,params=n,inputs=counts,config=conf.__dict__,tokenizer_sha256=sha((a.out/'tokenizer.json').read_bytes()),optimizer_steps=0,mode='preflight')
    if a.preflight:
        torch.manual_seed(17);s=Study(conf);d,_=draws(ds['train'],17,1);x=d[0][:1]
        # Real-DWIE-only causality check: change withheld targets, not student inputs.
        y=x.clone();y[:,CONTEXT+1:]=d[0][1:2,CONTEXT+1:]
        before=s.losses(x); other=s.losses(y)
        assert torch.equal(before[0],other[0]) and (before[1]!=other[1] or before[2]!=other[2])
        deployed_before=hash_model(s.core)
        for mode,(u,v) in ARMS.items():
            s.zero_grad(set_to_none=True);losses=s.losses(x)
            (losses[0]+u*losses[1]+v*losses[2]).backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in s.core.parameters())
            assert all(p.grad is None for p in s.target.parameters())
        assert deployed_before==hash_model(s.core)
        info.update(real_input_target_isolation=True,finite_core_gradients_all_three_arms=True,target_gradients_absent=True,unchanged_weights=True,cuda_available=torch.cuda.is_available())
        (a.out/'PREFLIGHT.json').write_text(json.dumps(info,indent=2)+'\n')
        print(json.dumps(info));return
    if not torch.cuda.is_available():raise SystemExit('CUDA required; refuses CPU research training')
    bf16=torch.cuda.is_bf16_supported()
    info.update(mode='gpu-study',hardware=torch.cuda.get_device_name(),precision=('bf16-autocast' if bf16 else 'fp32'),fits=[])
    for i,seed in enumerate(SEEDS):
        order=list(ARMS);order=order[i:]+order[:i]
        for arm in order:
            r=training(ds['train'],ds['dev'],conf,seed,arm,a.out,bf16)
            info['fits'].append(r); info['optimizer_steps']+=STEPS
            (a.out/'FITS.json').write_text(json.dumps(info,indent=2)+'\n')
            print(seed,arm,r['train_seconds'],flush=True)
if __name__=='__main__':main()
