"""Independent delimiter-based label/lineage audit and strict checkpoint replay."""
import itertools,json,sys,time,hashlib
from pathlib import Path
import numpy as np, torch
from safetensors.torch import load_file
import experiment as e
import extend
P=e.P; SHA=e.SHA
# Independent fixed-syntax parser, not the training generator's regex.
def parse(x):
    s=bytes(x).rstrip(b' '); sep=next(c for c in (b';',b'!',b'.') if c in s); records=s.split(sep);assert records[-1]==b''
    rs=[]
    for r in records[:-1]:
        assert len(r)==(3 if sep==b';' else 4) and (sep==b';' or r[2]==(61 if sep==b'!' else 47));a,b,v=r[0],r[1],r[-1];assert 97<=a<=104 and 97<=b<=104 and 65<=v<=72;rs.append(((a-97)*8+b-97,v))
    return rs
def table(x):return tuple(sorted(dict(parse(x)).items()))
def audit_data():
    old=e.OLD;lock=json.loads((old/'LOCK.json').read_text()); paths=list(lock['prior_files'])+list(str(p) for f in ('tapes','challenge_tapes','switch_tapes') for p in (old/f).glob('*.npz'));paths=sorted(set(paths));seen=set();n=0;hashchecks=0
    for path in paths:
        if path in lock['prior_files']:assert SHA(path)==lock['prior_files'][path];hashchecks+=1
        with np.load(path,allow_pickle=False) as d:
            for k in ('x','cx','ax'):
                if k in d:seen.update(table(x) for x in d[k]);n+=len(d[k])
    prior=len(seen);new=0;labels=0
    for panel in e.SCHED+e.EVAL:
        d=dict(np.load(P/'tapes'/f'{panel}.npz'))
        for x,cx,q,y,cy,latest,owners,same in zip(*(d[k] for k in ('x','cx','q','y','cy','latest','owners','same'))):
            r=parse(x);cr=parse(cx);who=[(int(s[1])-97)*8+int(s[2])-97 for s in q];assert len(set(who))==2;assert list(owners)==[k for k,v in r];assert list(y)==[dict(r)[k] for k in who] and list(cy)==[dict(cr)[k] for k in who];assert bool(same)==(y[0]==y[1]);assert list(latest)==[max(i for i,(a,v) in enumerate(r) if a==k) for k in who];changed=[i for i,(a,b) in enumerate(zip(r,cr)) if a!=b];assert changed==[latest[0]] and cy[0]!=y[0] and cy[1]==y[1];assert all(((k//8+k%8)%4==0)==panel.startswith('held') for k,v in r)
            for rs in (r,cr):
                tab=tuple(sorted(dict(rs).items()));assert tab not in seen;seen.add(tab);new+=1;labels+=2
    return dict(prior_rows=n,prior_unique=prior,historical_file_hashes=hashchecks,new_tables=new,independently_reconstructed_targets=labels,overlap=0)
def audit_fit(job):
    arm,mode,seed=job;torch.set_num_threads(1);o=P/'runs'/f'{arm}-{mode}-{seed}';rec=json.loads((o/'result.json').read_text());assert SHA(o/'weights.safetensors')==rec['sha'] and SHA(o/'resume.pt')==rec['resume_sha'] and SHA(P/'LOCK.json')==rec['lock_sha'];m=e.Model(arm,mode,seed);m.load_state_dict(load_file(str(o/'weights.safetensors')),strict=True);m.eval();n=0;maxerr=0.
    with np.load(o/'predictions.npz') as d:
        for panel in e.EVAL:
            metrics,p=e.evaluate(m,e.load(panel));
            for k,v in p.items():
                old=d[panel+'__'+k];assert np.array_equal(v,old),(job,panel,k,float(np.abs(v.astype(float)-old.astype(float)).max()));n+=v.size
            assert metrics==rec['metrics'][panel],(job,panel);maxerr=max(maxerr,metrics['max_decomp_error'])
    return dict(arm=arm,mode=mode,seed=seed,values=n,max_decomp_error=maxerr)
@torch.no_grad()
def reference(job):
    arm,seed=job;torch.set_num_threads(1)
    if arm=='attention':m=extend.Recency();m.load_state_dict(load_file(str(P/'parents'/f'attention-{seed}.safetensors')),strict=True);m.eval()
    else:m=e.Model(arm,'base',seed).eval()
    result={};raw={}
    for panel in e.EVAL:
        d=e.load(panel)
        if arm=='attention':
            p=[];c=[]
            for i in range(0,len(d['x']),32):
                p.append(m(d['x'][i:i+32],d['q'][i:i+32]).argmax(-1));c.append(m(d['cx'][i:i+32],d['q'][i:i+32]).argmax(-1))
            p=torch.cat(p);c=torch.cat(c);g=p==d['y'];cg=c==d['cy'];same=d['same'].bool();res=dict(n=len(p),pairs=int(g.all(-1).sum()),cf_pairs=int(cg.all(-1).sum()),both_pairs=int((g.all(-1)&cg.all(-1)).sum()),same_n=int(same.sum()),same_both=int((same&g.all(-1)&cg.all(-1)).sum()),target_both=int((g[:,0]&cg[:,0]).sum()),other_both=int((g[:,1]&cg[:,1]).sum()));pred={'x':p.numpy(),'cx':c.numpy()}
        else:res,pred=e.evaluate(m,d)
        result[panel]=res;raw.update({panel+'__'+k:v for k,v in pred.items()})
    o=P/'references'/f'{arm}-{seed}';o.mkdir(parents=True,exist_ok=True);(o/'result.json').write_text(json.dumps(result,indent=2));np.savez_compressed(o/'predictions.npz',**raw);return (arm,seed)
if __name__=='__main__':
    torch.set_num_threads(1);from concurrent.futures import ProcessPoolExecutor
    if sys.argv[1]=='data':
        r=audit_data();(P/'DATA_AUDIT.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
    elif sys.argv[1]=='reference':
        with ProcessPoolExecutor(3) as ex:print(list(ex.map(reference,itertools.product((*e.ARMS,'attention'),e.SEEDS))),flush=True)
    else:
        with ProcessPoolExecutor(4) as ex:r=list(ex.map(audit_fit,itertools.product(e.ARMS,e.MODES,e.SEEDS)))
        d=dict(fits=len(r),values=sum(x['values'] for x in r),max_decomp_error=max(x['max_decomp_error'] for x in r),replays=r);(P/'REPLAY_AUDIT.json').write_text(json.dumps(d,indent=2));print(d,flush=True)
