import json,sys,itertools,time
from pathlib import Path
import numpy as np, torch
from safetensors.torch import load_file
import experiment as e,extension010 as x,audit010 as a
P=e.P;SHA=e.SHA
JOBS=[('A',arm,mode,s) for arm,mode,s in itertools.product(e.ARMS,e.MODES,e.SEEDS)]+[('B','attention' if mode=='attention' else 'b4',mode,s) for mode,s in itertools.product((*x.MODES,'attention'),e.SEEDS)]+[('parent',arm,'frozen',s) for arm,s in itertools.product((*e.ARMS,'attention'),e.SEEDS)]
def restore(job):
    family,arm,mode,seed=job
    if arm=='attention':m=x.attention(seed)
    else:m=e.Model(arm,mode if family=='A' else 'wide' if family=='B' else 'base',seed)
    if family=='A':o=P/'runs'/f'{arm}-{mode}-{seed}'
    elif family=='B':o=P/'extension_runs'/f'{mode}-{seed}'
    else:o=None
    if o is not None:
        r=json.loads((o/'result.json').read_text());assert SHA(o/'weights.safetensors')==r['sha'] and SHA(o/'resume.pt')==r['resume_sha'];m.load_state_dict(load_file(str(o/'weights.safetensors')),strict=True)
    return m.eval()
def replay(job):
    torch.set_num_threads(1);family,arm,mode,seed=job;m=restore(job);o=P/'fresh_results'/f'{family}-{arm}-{mode}-{seed}';r=json.loads((o/'result.json').read_text());n=0
    with np.load(o/'predictions.npz') as saved:
        for panel in e.EVAL:
            d=x.load(panel);res,p=(x.eval_attention(m,d) if arm=='attention' else e.evaluate(m,d));assert res==r['metrics'][panel],(job,panel)
            for k,v in p.items():assert np.array_equal(v,saved[panel+'__'+k]),(job,panel,k);n+=v.size
    assert n==r['prediction_values'];return dict(family=family,arm=arm,mode=mode,seed=seed,values=n)
def fresh_data():
    # Independently reconstruct all new evaluation targets; earlier table collision
    # audit used independent delimiter parser in extension prep.
    seen=set();n=0
    for panel in e.EVAL:
        d=dict(np.load(x.ROOT/f'{panel}.npz'))
        for u,v,q,y,cy,latest,owners,same in zip(*(d[k] for k in ('x','cx','q','y','cy','latest','owners','same'))):
            r=a.parse(u);s=a.parse(v);who=[(int(w[1])-97)*8+int(w[2])-97 for w in q];assert list(owners)==[k for k,v in r];assert list(y)==[dict(r)[k] for k in who] and list(cy)==[dict(s)[k] for k in who];assert list(latest)==[max(i for i,(k,v) in enumerate(r) if k==j) for j in who];assert bool(same)==(y[0]==y[1]);assert [i for i,(r1,r2) in enumerate(zip(r,s)) if r1!=r2]==[latest[0]];assert cy[0]!=y[0] and cy[1]==y[1];assert all(((k//8+k%8)%4==0)==panel.startswith('held') for k,v in r)
            for w in (r,s):t=tuple(sorted(dict(w).items()));assert t not in seen;seen.add(t);n+=2
    return {'fresh_unique_tables':len(seen),'fresh_reconstructed_targets':n}
@torch.inference_mode()
def timing():
    torch.set_num_threads(1);records=[];groups=[('A','delta','base'),('A','delta','joint'),('A','b4','base'),('A','b4','joint'),('B','b4','soft'),('B','attention','attention')];d=x.load('familiar-s0-24');u,q=d['x'][:1],d['q'][:1,:1];rng=np.random.default_rng(1010)
    for seed in e.SEEDS:
        models={g:restore((*g,seed)) for g in groups};times={g:[] for g in groups}
        for m in models.values():
            for _ in range(8):m(u,q)
        for _ in range(30):
            for idx in rng.permutation(len(groups)):
                g=groups[idx];t=time.perf_counter_ns();models[g](u,q);times[g].append((time.perf_counter_ns()-t)/1e6)
        records.extend(dict(family=g[0],arm=g[1],mode=g[2],seed=seed,median_ms=float(np.median(times[g])),times_ms=times[g]) for g in groups)
    return {'history_bytes':u.shape[1],'queries':1,'repetitions':30,'records':records}
def bootstrap():
    out={};rng=np.random.default_rng(1012)
    for panel in e.EVAL:
        d=x.load(panel);y=d['y'].numpy();cy=d['cy'].numpy();n=len(y);indices=rng.integers(n,size=(10000,n));vals={}
        for family,arm,mode in [('A','delta','base'),('A','delta','joint'),('A','delta','wide'),('A','b4','base'),('A','b4','wide'),('A','b4','joint'),('B','b4','identity'),('B','b4','soft'),('B','b4','both'),('parent','b4','frozen'),('parent','delta','frozen')]:
            seeds=[]
            for seed in e.SEEDS:
                with np.load(P/'fresh_results'/f'{family}-{arm}-{mode}-{seed}'/'predictions.npz') as z:
                    orig=(z[panel+'__x']==y).all(-1);cf=(z[panel+'__cx']==cy).all(-1);seeds.append(np.stack([orig,orig&cf],-1))
            vals[(family,arm,mode)]=np.stack(seeds).mean(0)
        pairs=[(('A','delta','joint'),('A','delta','wide')),(('A','b4','joint'),('A','b4','wide')),(('B','b4','soft'),('A','b4','wide')),(('B','b4','soft'),('parent','b4','frozen'))];out[panel]={}
        for aa,bb in pairs:
            delta=vals[aa]-vals[bb];samples=delta[indices].mean(1)*100;out[panel]['-'.join(aa)+'_vs_'+'-'.join(bb)]={'gain_pp':(delta.mean(0)*100).tolist(),'ci95':np.quantile(samples,[.025,.975],axis=0).T.tolist()}
    return out
if __name__=='__main__':
    torch.set_num_threads(1);from concurrent.futures import ProcessPoolExecutor
    assert all(SHA(P/k)==v for k,v in json.loads((P/'LOCK.json').read_text()).items());assert all(SHA(P/k)==v for k,v in json.loads((P/'EXTENSION_LOCK.json').read_text()).items());
    with ProcessPoolExecutor(4) as ex:rows=list(ex.map(replay,JOBS))
    d=dict(fresh_replay_models=len(rows),fresh_values=sum(r['values'] for r in rows),data=fresh_data(),rows=rows);(P/'FINAL_AUDIT.json').write_text(json.dumps(d,indent=2));print('AUDIT',d['fresh_replay_models'],d['fresh_values'],d['data'],flush=True);(P/'BOOTSTRAP.json').write_text(json.dumps(bootstrap(),indent=2));(P/'COST.json').write_text(json.dumps(timing(),indent=2));print('DONE',flush=True)
