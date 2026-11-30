import itertools,sys,json,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import run009 as a
P=a.P;SHA=a.SHA;MODES=('none','clock','identity','both');STEPS=256;B=128

def prep():
    seen,n,files=a.prior();before=len(seen)
    for p in (P/'tapes').glob('*.npz'):
        with np.load(p) as z:
            for k in ('x','cx'):seen.update(a.canon(x) for x in z[k]);n+=len(z[k])
    prev=len(seen);t=P/'challenge_tapes';t.mkdir();r=np.random.default_rng(991026);counts={}
    for dom,s,load in [('held',0,8),('held',1,8),('held',2,8),('held',0,16),('familiar',0,24)]:
        d=a.generate(r,load,256,dom=='held',s,seen);name=f'{dom}-s{s}-{load}';np.savez_compressed(t/f'{name}.npz',**d);counts[name]=len(d['x'])
    assert len(seen)-prev==2*sum(counts.values());lock={'source':{n:SHA(P/n) for n in ('challenge009.py','CHALLENGE_PROTOCOL.md','run009.py','LOCK.json')},'tapes':{p.name:SHA(p) for p in t.glob('*.npz')},'prior_and_009A_tables':prev,'prior_input_rows':n,'new_tables':len(seen)-prev,'counts':counts};(P/'CHALLENGE_LOCK.json').write_text(json.dumps(lock,indent=2));print('CHALLENGE PREPARED',lock['new_tables'],flush=True)

class Challenge(a.Verifier):
    def forward(self,base,tag,witness,mode):
        # Common query vector only, explicitly suppress payload, aff, confidence, strength.
        base=torch.cat([base[...,:64],base[...,64:]*0],-1)
        t=self.project(tag);w=self.project(witness)
        t=torch.cat([F.normalize(t[...,:5],dim=-1,eps=1e-7),F.normalize(t[...,5:],dim=-1,eps=1e-7)],-1);w=torch.cat([F.normalize(w[...,:5],dim=-1,eps=1e-7),F.normalize(w[...,5:],dim=-1,eps=1e-7)],-1)
        if mode=='none':t=t*0;w=w*0
        elif mode=='clock':t=torch.cat([t[...,:5]*0,t[...,5:]],-1);w=torch.cat([w[...,:5]*0,w[...,5:]],-1)
        elif mode=='identity':t=torch.cat([t[...,:5],t[...,5:]*0],-1);w=torch.cat([w[...,:5],w[...,5:]*0],-1)
        return self.net(torch.cat([base,t,w],-1)).squeeze(-1)

@torch.no_grad()
def cache(m,p):
    d=dict(np.load(p));r,i,e=a.cache_panel(m,d);return {k:i[k] for k in ('base','tag','witness')},d['isolated'],d['y'][:,0],i['logits'].argmax(-1),e

def measures(s,pos,lab,pred):
    # strict ties are not successes, unlike argmax tie selecting first candidate.
    w1=s[:,0]>s[:,1];w2=s[:,0]>s[:,2];later=pos[:,2]>pos[:,0];m1=(pred[:,0]==lab)&(pred[:,1]==lab);m2=(pred[:,0]==lab)&(pred[:,2]==lab)
    return dict(n=len(s),stale=int(w1.sum()),wrong=int(w2.sum()),both=int((w1&w2).sum()),ties_stale=int((s[:,0]==s[:,1]).sum()),ties_wrong=int((s[:,0]==s[:,2]).sum()),wrong_later_n=int(later.sum()),wrong_later=int((w2&later).sum()),wrong_earlier_n=int((~later).sum()),wrong_earlier=int((w2&~later).sum()),same_answer_stale_n=int(m1.sum()),same_answer_stale=int((m1&w1).sum()),same_answer_wrong_n=int(m2.sum()),same_answer_wrong=int((m2&w2).sum()))

def fit(job):
    arm,seed=job;torch.set_num_threads(1);m=a.parent(arm,seed);out=P/'challenge_runs'/f'{arm}-{seed}';out.mkdir(parents=True,exist_ok=False);tr=[];ev={};maxerr=0.
    for f in sorted((P/'tapes').glob('train*.npz')):
        d,_,_,_,e=cache(m,f);maxerr=max(maxerr,e);tr.append(d)
    tr=a.cat(tr)
    for f in sorted((P/'challenge_tapes').glob('*.npz')):
        d,pos,lab,pred,e=cache(m,f);maxerr=max(maxerr,e);ev[f.stem]=(d,torch.as_tensor(pos),torch.as_tensor(lab),pred)
    result={};saved={}
    for mode in MODES:
        torch.manual_seed(seed+9910);model=Challenge();opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01);rng=torch.Generator().manual_seed(seed+9911);logs=[]
        for j in range(STEPS):
            idx=torch.randint(len(tr['base']),(B,),generator=rng);s=model(**{k:v[idx] for k,v in tr.items()},mode=mode);loss=F.cross_entropy(s,torch.zeros(B,dtype=torch.long));opt.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(model.parameters(),1);assert torch.isfinite(gn);opt.step()
            if (j+1)%64==0:logs.append(float(loss.detach()))
        save_file(model.state_dict(),str(out/f'{mode}.safetensors'));torch.save({'opt':opt.state_dict(),'rng':rng.get_state(),'step':STEPS},out/f'{mode}.pt');model.load_state_dict(load_file(str(out/f'{mode}.safetensors')),strict=True);model.eval();panels={}
        with torch.no_grad():
            for name,(d,pos,lab,pred) in ev.items():
                s=model(**d,mode=mode);perm=torch.tensor([2,0,1]);sw=model(**{k:v[:,perm] for k,v in d.items()},mode=mode);assert torch.allclose(sw,s[:,perm],atol=1e-6,rtol=1e-6);query_sham={**d,'base':d['base'].roll(1,0)};ref_sham={**d,'witness':d['witness'].roll(1,0)};sh=model(**query_sham,mode=mode);rh=model(**ref_sham,mode=mode);mm=measures(s,pos,lab,pred);mm['query_shuffle_both']=measures(sh,pos,lab,pred)['both'];mm['reference_shuffle_both']=measures(rh,pos,lab,pred)['both'];panels[name]=mm
                saved[f'{mode}__{name}__score']=s.numpy();saved[f'{mode}__{name}__query_shuffle']=sh.numpy();saved[f'{mode}__{name}__reference_shuffle']=rh.numpy();saved[f'{name}__isolated_pred']=pred.numpy()
        result[mode]=dict(params=sum(p.numel() for p in model.parameters()),logs=logs,sha=SHA(out/f'{mode}.safetensors'),resume_sha=SHA(out/f'{mode}.pt'),panels=panels);print('CHALLENGE',arm,seed,mode,panels['held-s0-8'],flush=True)
    np.savez_compressed(out/'predictions.npz',**saved);(out/'result.json').write_text(json.dumps(dict(arm=arm,seed=seed,max_adjoint_error=maxerr,steps=STEPS,triplets=STEPS*B,modes=result),indent=2))
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if sys.argv[1]=='prep':prep()
    else:
        lock=json.loads((P/'CHALLENGE_LOCK.json').read_text());assert all(SHA(P/k)==v for k,v in lock['source'].items());assert all(SHA(P/'challenge_tapes'/k)==v for k,v in lock['tapes'].items());from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(3) as pool:list(pool.map(fit,itertools.product(a.ARMS,a.SEEDS)))
