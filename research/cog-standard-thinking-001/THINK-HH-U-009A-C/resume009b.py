import sys,json,itertools,time,hashlib
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import challenge009 as c,run009 as a
P=a.P;SHA=a.SHA

def fit(job):
    arm,seed=job;torch.set_num_threads(1);m=a.parent(arm,seed);out=P/'challenge_runs'/f'{arm}-{seed}';out.mkdir(parents=True,exist_ok=True);tr=[];ev={};maxerr=0.
    for f in sorted((P/'tapes').glob('train*.npz')):
        d,_,_,_,e=c.cache(m,f);maxerr=max(maxerr,e);tr.append(d)
    tr=a.cat(tr)
    for f in sorted((P/'challenge_tapes').glob('*.npz')):
        d,pos,lab,pred,e=c.cache(m,f);maxerr=max(maxerr,e);ev[f.stem]=(d,torch.as_tensor(pos),torch.as_tensor(lab),pred)
    result={};saved={};recovered=0;new=0
    for mode in c.MODES:
        torch.manual_seed(seed+9910);model=c.Challenge();opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01);rng=torch.Generator().manual_seed(seed+9911);logs=[];w=out/f'{mode}.safetensors';p=out/f'{mode}.pt'
        if w.exists() or p.exists():
            assert w.exists() and p.exists();ck=torch.load(p,weights_only=True);assert ck['step']==c.STEPS;model.load_state_dict(load_file(str(w)),strict=True);opt.load_state_dict(ck['opt']);rng.set_state(ck['rng']);recovered+=1;origin='saved_before_interruption'
        else:
            origin='completed_on_resume';new+=1
            for j in range(c.STEPS):
                idx=torch.randint(len(tr['base']),(c.B,),generator=rng);s=model(**{k:v[idx] for k,v in tr.items()},mode=mode);loss=F.cross_entropy(s,torch.zeros(c.B,dtype=torch.long));opt.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(model.parameters(),1);assert torch.isfinite(gn);opt.step()
                if (j+1)%64==0:logs.append(float(loss.detach()))
            save_file(model.state_dict(),str(w));torch.save({'opt':opt.state_dict(),'rng':rng.get_state(),'step':c.STEPS},p)
        model.load_state_dict(load_file(str(w)),strict=True);model.eval();panels={};permmax=0.;changes=0
        with torch.no_grad():
            for name,(d,pos,lab,pred) in ev.items():
                s=model(**d,mode=mode);perm=torch.tensor([2,0,1]);sw=model(**{k:v[:,perm] for k,v in d.items()},mode=mode);dmax=float((sw-s[:,perm]).abs().max());permmax=max(permmax,dmax);assert dmax<=1e-4,(arm,seed,mode,name,dmax);unperm=sw[:,torch.argsort(perm)];ch=int(((s[:,0:1]>s[:,1:])!=(unperm[:,0:1]>unperm[:,1:])).sum());changes+=ch
                query_sham={**d,'base':d['base'].roll(1,0)};ref_sham={**d,'witness':d['witness'].roll(1,0)};sh=model(**query_sham,mode=mode);rh=model(**ref_sham,mode=mode);mm=c.measures(s,pos,lab,pred);mm['query_shuffle_both']=c.measures(sh,pos,lab,pred)['both'];mm['reference_shuffle_both']=c.measures(rh,pos,lab,pred)['both'];panels[name]=mm
                saved[f'{mode}__{name}__score']=s.numpy();saved[f'{mode}__{name}__query_shuffle']=sh.numpy();saved[f'{mode}__{name}__reference_shuffle']=rh.numpy();saved[f'{name}__isolated_pred']=pred.numpy()
        result[mode]=dict(params=sum(p.numel() for p in model.parameters()),origin=origin,logs=logs,sha=SHA(w),resume_sha=SHA(p),permutation_max_error=permmax,permutation_preference_changes=changes,panels=panels);print('RESUME',arm,seed,mode,origin,permmax,changes,panels['held-s0-8'],flush=True)
    np.savez_compressed(out/'predictions.npz',**saved);(out/'result.json').write_text(json.dumps(dict(arm=arm,seed=seed,max_adjoint_error=maxerr,steps=c.STEPS,triplets=c.STEPS*c.B,modes=result,recovered=recovered,new=new),indent=2))
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);lock=json.loads((P/'CHALLENGE_LOCK.json').read_text());assert all(SHA(P/k)==v for k,v in lock['source'].items());assert all(SHA(P/'challenge_tapes'/k)==v for k,v in lock['tapes'].items());from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as pool:list(pool.map(fit,itertools.product(a.ARMS,a.SEEDS)))
