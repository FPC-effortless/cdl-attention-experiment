import json,sys,itertools,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import experiment as e
import extend
import audit010 as au
P=e.P;SHA=e.SHA;MODES=('identity','soft','both');ROOT=P/'fresh_tapes'
def prep():
    lock=json.loads((e.OLD/'LOCK.json').read_text()); paths=sorted(set(list(lock['prior_files'])+list(str(p) for f in ('tapes','challenge_tapes','switch_tapes') for p in (e.OLD/f).glob('*.npz'))+list(str(p) for p in (P/'tapes').glob('*.npz'))));seen=set();n=0
    for path in paths:
        with np.load(path,allow_pickle=False) as d:
            for k in ('x','cx','ax'):
                if k in d:seen.update(au.table(x) for x in d[k]);n+=len(d[k])
    # e.gen expects owner strings as canonical keys; convert exact independent parser keys.
    seen2={tuple((chr(97+k//8)+chr(97+k%8),v) for k,v in t) for t in seen};assert len(seen2)==len(seen);before=len(seen2);ROOT.mkdir();rng=np.random.default_rng(10112026)
    for p in e.EVAL:
        split,ss,nload=p.split('-');d=e.gen(rng,int(nload),int(ss[1]),split=='held',128,seen2);np.savez_compressed(ROOT/f'{p}.npz',**d)
        for k in ('x','cx'):
            for x in d[k]:tab=au.table(x);assert tab not in seen;seen.add(tab)
    assert len(seen2)-before==2*128*len(e.EVAL)==len(seen)-before
    files=[P/'extension010.py',P/'EXTENSION_PROTOCOL.md',P/'LOCK.json',P/'audit010.py',*ROOT.glob('*.npz')];(P/'EXTENSION_LOCK.json').write_text(json.dumps({str(f.relative_to(P)):SHA(f) for f in files},indent=2));(P/'FRESH_SPLIT.json').write_text(json.dumps(dict(prior_rows=n,prior_unique=before,new_tables=len(seen)-before,overlap=0),indent=2));print('fresh locked',len(seen)-before,flush=True)
def load(p):return {k:torch.from_numpy(v).long() for k,v in dict(np.load(ROOT/f'{p}.npz')).items()}
@torch.no_grad()
def eval_attention(m,d):
    p=[];c=[]
    for i in range(0,len(d['x']),32):
        p.append(m(d['x'][i:i+32],d['q'][i:i+32]).argmax(-1));c.append(m(d['cx'][i:i+32],d['q'][i:i+32]).argmax(-1))
    p=torch.cat(p);c=torch.cat(c);g=p==d['y'];cg=c==d['cy'];same=d['same'].bool();both=g.all(-1)&cg.all(-1);res=dict(n=len(p),pairs=int(g.all(-1).sum()),cf_pairs=int(cg.all(-1).sum()),both_pairs=int(both.sum()),same_n=int(same.sum()),same_both=int((same&both).sum()),target_both=int((g[:,0]&cg[:,0]).sum()),other_both=int((g[:,1]&cg[:,1]).sum()));return res,dict(x=p.numpy(),cx=c.numpy())
def attention(seed):
    m=extend.Recency();m.load_state_dict(load_file(str(P/'parents'/f'attention-{seed}.safetensors')),strict=True);return m
def fit(job):
    mode,seed=job;torch.set_num_threads(1);torch.manual_seed(seed+10100);m=attention(seed) if mode=='attention' else e.Model('b4','wide',seed);m.train();opt=torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=.01);rng=torch.Generator().manual_seed(seed+10101);tapes={p:e.load(p) for p in e.SCHED};o=P/'extension_runs'/f'{mode}-{seed}';o.mkdir(parents=True,exist_ok=False);logs=[];start=time.perf_counter()
    for i in range(e.STEPS):
        t=tapes[e.SCHED[i%len(e.SCHED)]];ix=torch.randint(len(t['x']),(e.B,),generator=rng);d=e.sample(t,ix);cf=torch.rand(e.B,generator=rng)<.5;x=torch.where(cf[:,None],d['cx'],d['x']);y=torch.where(cf[:,None],d['cy'],d['y']);q=d['q'];il=vl=pl=torch.zeros(())
        if mode=='attention':ce=F.cross_entropy(m(x,q).flatten(0,1),y.flatten());loss=ce
        else:
            (z,r,w,pr,s),fac,M=m(x,q);ce=F.nll_loss(z.flatten(0,1),y.flatten());loss=ce
            if mode in ('identity','both'):
                tag=(w[...,None]*r[...,16:]).sum(-2);il=F.cross_entropy(m.ident(tag).reshape(-1,8),(q[...,1:3]-97).reshape(-1));last=((d['latest']+1)*(x.shape[1]//d['owners'].shape[1])-1)/128;vl=F.smooth_l1_loss(m.version(tag).squeeze(-1),last);loss=loss+.25*il+.25*vl
            if mode in ('soft','both'):
                with torch.no_grad():
                    rc,frac,_=e.attribution(fac,pr,d['latest'],d['owners'],m.K,m.D);norm=rc[...,:16].norm(dim=-1);cur=norm.gather(-1,d['latest'][:,:,None,None].expand(-1,-1,m.K,1)).squeeze(-1);mass=cur*frac;target=(mass+1e-9)/(mass+1e-9).sum(-1,keepdim=True)
                pl=-(target*s.log_softmax(-1)).sum(-1).mean();loss=loss+.15*pl
        opt.zero_grad(set_to_none=True);loss.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),1);assert torch.isfinite(gn);opt.step()
        if (i+1)%96==0:logs.append([i+1,float(ce.detach()),float(il.detach()),float(vl.detach()),float(pl.detach())]);print('STEP',mode,seed,logs[-1],flush=True)
    save_file({k:v.detach().contiguous() for k,v in m.state_dict().items()},str(o/'weights.safetensors'));torch.save({'optimizer':opt.state_dict(),'rng':rng.get_state(),'torch_rng':torch.get_rng_state(),'step':e.STEPS},o/'resume.pt');m.load_state_dict(load_file(str(o/'weights.safetensors')),strict=True);m.eval();(o/'result.json').write_text(json.dumps(dict(mode=mode,seed=seed,steps=e.STEPS,targets=e.STEPS*e.B*2,params=sum(p.numel() for p in m.parameters()),sha=SHA(o/'weights.safetensors'),resume_sha=SHA(o/'resume.pt'),lock_sha=SHA(P/'EXTENSION_LOCK.json'),seconds=time.perf_counter()-start,logs=logs),indent=2));print('DONE',mode,seed,flush=True)
def evaluate(job):
    family,arm,mode,seed=job;torch.set_num_threads(1)
    if arm=='attention':m=attention(seed)
    else:m=e.Model(arm,mode if family=='A' else 'wide' if family=='B' else 'base',seed)
    if family=='A':o=P/'runs'/f'{arm}-{mode}-{seed}'
    elif family=='B':o=P/'extension_runs'/f'{mode}-{seed}'
    else:o=None
    if o is not None:
        r=json.loads((o/'result.json').read_text());assert SHA(o/'weights.safetensors')==r['sha'] and SHA(o/'resume.pt')==r['resume_sha'];m.load_state_dict(load_file(str(o/'weights.safetensors')),strict=True)
    m.eval();metrics={};pred={}
    for panel in e.EVAL:
        d=load(panel);metrics[panel],p=(eval_attention(m,d) if arm=='attention' else e.evaluate(m,d));pred.update({panel+'__'+k:v for k,v in p.items()})
    out=P/'fresh_results'/f'{family}-{arm}-{mode}-{seed}';out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'predictions.npz',**pred);(out/'result.json').write_text(json.dumps(dict(family=family,arm=arm,mode=mode,seed=seed,metrics=metrics,prediction_values=sum(v.size for v in pred.values())),indent=2));print('FRESH',family,arm,mode,seed,{p:metrics[p]['pairs'] for p in e.EVAL},flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);from concurrent.futures import ProcessPoolExecutor
    if sys.argv[1]=='prep':prep()
    else:
        assert all(SHA(P/k)==v for k,v in json.loads((P/'EXTENSION_LOCK.json').read_text()).items());
        if sys.argv[1]=='fit':
            with ProcessPoolExecutor(4) as ex:list(ex.map(fit,itertools.product((*MODES,'attention'),e.SEEDS)))
        else:
            jobs=[('A',arm,mode,s) for arm,mode,s in itertools.product(e.ARMS,e.MODES,e.SEEDS)]+[('B','attention' if mode=='attention' else 'b4',mode,s) for mode,s in itertools.product((*MODES,'attention'),e.SEEDS)]+[('parent',arm,'frozen',s) for arm,s in itertools.product((*e.ARMS,'attention'),e.SEEDS)];
            with ProcessPoolExecutor(4) as ex:list(ex.map(evaluate,jobs))
