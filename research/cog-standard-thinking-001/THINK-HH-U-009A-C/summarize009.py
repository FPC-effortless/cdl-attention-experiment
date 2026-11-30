import json,glob,itertools,time,statistics
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from safetensors.torch import load_file
import run009 as a,audit009 as au
P=a.P;SHA=a.SHA

def summary():
    result={};rng=np.random.default_rng(993027);pairs=[]
    for phase,fold,tape in [('A','runs','tapes'),('B','challenge_runs','challenge_tapes'),('C','switch_runs','switch_tapes')]:
        rows=[json.loads(p.read_text()) for p in sorted((P/fold).glob('*/result.json'))];s={}
        for arm in a.ARMS:
            rs=[r for r in rows if r['arm']==arm];panels=next(iter(rs[0]['modes'].values()))['panels'];s[arm]={}
            for name in panels:
                s[arm][name]={}
                for mode in rs[0]['modes']:
                    vals=[r['modes'][mode]['panels'][name] for r in rs];s[arm][name][mode]={k:sum(v[k] for v in vals) for k in vals[0]}
                with np.load(P/tape/f'{name}.npz') as z:y=z['y']
                diffs=[]
                for seed in a.SEEDS:
                    with np.load(P/fold/f'{arm}-{seed}'/'predictions.npz') as p:
                        if phase=='A':comp=(p[f'tag__{name}__orig__pred']==y).all(1);base=(p[f'tag__{name}__orig__fixed']==y).all(1)
                        elif phase=='B':
                            sc=p[f'both__{name}__score'];sb=p[f'clock__{name}__score'];comp=(sc[:,0]>sc[:,1])&(sc[:,0]>sc[:,2]);base=(sb[:,0]>sb[:,1])&(sb[:,0]>sb[:,2])
                        else:
                            sc=p[f'combined__{name}__score'];sb=p[f'strength__{name}__score'];comp=(sc[:,0,0]>sc[:,0,1])&(sc[:,1,1]>sc[:,1,0]);base=(sb[:,0,0]>sb[:,0,1])&(sb[:,1,1]>sb[:,1,0])
                        diffs.append(comp.astype(float)-base.astype(float))
                ds=np.stack(diffs).mean(0);idx=rng.integers(len(ds),size=(10000,len(ds)));lo,hi=np.percentile(ds[idx].mean(1),[2.5,97.5]);pairs.append(dict(phase=phase,arm=arm,panel=name,delta_pp=float(ds.mean()*100),conditional_world_bootstrap_95=[float(lo*100),float(hi*100)],n_worlds=len(ds),fixed_seeds=list(a.SEEDS)))
        result[phase]=s
    old={};control={}
    for arm in a.ARMS:
        rs=[json.loads((P/'runs'/f'{arm}-{seed}'/'old008D_metrics.json').read_text()) for seed in a.SEEDS];old[arm]={name:{k:sum(r[name][k] for r in rs) for k in rs[0][name]} for name in rs[0]}
    for name in old['b4']:
        y=np.load(P/'tapes'/f'{name}.npz')['y'];control[name]={}
        for method in ('delta','attention'):
            n=0
            for seed in a.SEEDS:
                with np.load(P/'runs'/f'b4-{seed}'/'historical_controls.npz') as z:n+=int((z[method+'__'+name][:,0]==y).all(1).sum())
            control[name][method]=n
    result['historic_008D']=old;result['historic_006_controls']=control;result['paired_intervals']=pairs
    (P/'SUMMARY.json').write_text(json.dumps(result,indent=2));print('summary',len(pairs),'intervals',flush=True)

@torch.inference_mode()
def cost():
    torch.set_num_threads(1);res={};rng=np.random.default_rng(993028)
    for arm,seed in itertools.product(a.ARMS,a.SEEDS):
        m=a.parent(arm,seed);v=a.Verifier();v.load_state_dict(load_file(str(P/'runs'/f'{arm}-{seed}'/'tag.safetensors')),strict=True);v.eval();res[f'{arm}-{seed}']={}
        for name in ('held-s0-8','held-s0-16','familiar-s0-24'):
            d=np.load(P/'tapes'/f'{name}.npz');x=torch.as_tensor(d['x'][:1],dtype=torch.long);q=torch.as_tensor(d['q'][:1,:1],dtype=torch.long);K=m.nb;D=m.dim
            def zquery():
                z=F.normalize(m.read(m.local(q.flatten(0,1))[:,-1]).reshape(1,1,64),dim=-1);return z,(m.router(z)*8).log_softmax(-1),F.normalize(m.project(z),dim=-1)
            def base_all():
                M=m.acquire(x);z,aff,pr=zquery();reads=torch.einsum('bqd,bkdm->bqkm',pr,M.reshape(1,K,D,16));return (m.dec(reads).softmax(-1)*aff.exp()[...,None]).sum(-2)
            def full():
                M=au.compact_state(m,v,x,x.shape[1]);z,aff,pr=zquery();r,t=torch.einsum('bqd,bkdm->bqkm',pr,M.reshape(1,K,D,24)).split([16,8],-1);w=(t*aff.exp()[...,None]).sum(-2);base,_,ww,l=a.pack(m,r,t,z,aff,w);sc=v.net(torch.cat([base,t,ww],-1)).squeeze(-1);return (l.softmax(-1)*(aff+F.logsigmoid(sc)).softmax(-1)[...,None]).sum(-2)
            modes={'top1':lambda:m.answer(m.acquire(x),q),'fixed_all':base_all,'tag_all':full};raw={k:[] for k in modes}
            for f in modes.values():
                for _ in range(4):f()
            for i in range(30):
                for k in rng.permutation(list(modes)):
                    t=time.perf_counter_ns();modes[k]();raw[k].append((time.perf_counter_ns()-t)/1e6)
            res[f'{arm}-{seed}'][name]={k:{'median_ms':statistics.median(v),'raw_ms':v} for k,v in raw.items()}
    (P/'COST.json').write_text(json.dumps(res,indent=2));print('cost complete',flush=True)
if __name__=='__main__':summary();cost()
