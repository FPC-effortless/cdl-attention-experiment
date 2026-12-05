"""Verify the two fixed BUILD-004 fits and recompute Quoref DEV metrics from source spans."""
import argparse, hashlib, json, math, zipfile
from pathlib import Path
import numpy as np
import torch
from reader import load,split,sha,QUOREF_SHA
from official_drop import get_metrics

def verify(data, mapping, archive, out):
    assert sha(data.read_bytes())==QUOREF_SHA
    assert sha(mapping.read_bytes())=='809152a4e09cf3fed5be2e3679a21dca3c1b33d652e3f312a2a8d99182741772'
    mm=json.loads(mapping.read_text())
    pars=[(i,p) for i,d in enumerate(split(data,'dev')) for p in d['paragraphs']]
    train=split(data,'train')
    titles={str(d['title']).casefold().strip() for d in train}
    tctx={sha(' '.join(p['context'].split()).casefold().encode()) for d in train for p in d['paragraphs']}
    dev=split(data,'dev')
    same_titles={i for i,d in enumerate(dev) if d['title'].casefold().strip() in titles}
    same_ctx={j for j,(i,p) in enumerate(pars) if sha(' '.join(p['context'].split()).casefold().encode()) in tctx}
    gold={q['id']:(i,j,p['context'],tuple(a['text'] for a in q['answers'])) for j,(i,p) in enumerate(pars) for q in p['qas']}
    assert len(gold)==2418
    sums={}; arms={}; complete_expected={'free-17.pt','gqa-17.pt','free-dev.jsonl','gqa-dev.jsonl','free-dev.summary.json','gqa-dev.summary.json','free-17.started.json','gqa-17.started.json'}
    rng=np.random.default_rng(20261205)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==complete_expected
        for arm in ('free','gqa'):
            b=z.read(f'{arm}-17.pt'); p=out/f'{arm}-17.pt'; p.write_bytes(b)
            c=torch.load(p,map_location='cpu',weights_only=True); r=c['run']
            assert r['steps']==2400 and r['seed']==17 and r['arm']==arm and r['n_eligible']==16997 and r['n_skipped']==415 and 'RTX PRO 6000' in r['device'] and r['phase']=='matched-scratch' and not r['smoke']
            started=json.loads(z.read(f'{arm}-17.started.json'));assert started['step']==1 and all(started[k]==r[k] for k in ('arm','seed','params','batch','lr','device','n_eligible','n_skipped','phase'))
            assert r['params']==sum(t.numel() for t in c['reader'].values())==1717250
            assert all(torch.isfinite(t).all() for t in c['reader'].values())
            m,t=load(p,'cpu')
            q0=next(q for q in pars[0][1]['qas'])
            del m,t
            rr=[json.loads(l) for l in z.read(f'{arm}-dev.jsonl').splitlines()]
            assert len(rr)==len(gold) and set(gold)=={r['id'] for r in rr}
            v={}; slices={'all':[],'single':[],'multi':[],'exact_overlap_screened':[]}
            for s in rr:
                q=s['id']; i,j,ctx,a=gold[q]; mi,mj=mm[q]['article'],mm[q]['paragraph']; assert i!=mi and pars[mj][0]==mi and (s['article'],s['paragraph'])==(i,j)
                vals=[]
                for k,cx in [('correct',ctx),('unrelated',pars[mj][1]['context'])]:
                    x=s[k]; assert isinstance(x['start'],int) and isinstance(x['end'],int) and x['answer'] and 0<=x['start']<x['end']<=len(cx) and cx[x['start']:x['end']]==x['answer']
                    vals.append(get_metrics(x['answer'],a) if a[0].strip() else (0,0))
                assert np.allclose(vals,s['scores'])
                slices['all'].append(vals); slices['single' if len(a)==1 else 'multi'].append(vals)
                if i not in same_titles and j not in same_ctx:slices['exact_overlap_screened'].append(vals)
                v[q]=vals
            k=json.loads(z.read(f'{arm}-dev.summary.json'))
            assert k['checkpoint_sha256']==sha(b) and not k['smoke'] and k['scoring_device']=='cuda'
            sums[arm]={}
            for name,values in slices.items():
                q=np.array(values); sums[arm][name]=dict(n=len(q),exact=q[:,:,0].sum(0).astype(int).tolist(),means=q.mean(0).tolist())
                if name in k['scores']:assert np.allclose(sums[arm][name]['means'],k['scores'][name]['mean_scores'])
            sums[arm].update(p50_ms=k['p50_ms'],p95_ms=k['p95_ms'],checkpoint_sha256=sha(b),run=r)
            arms[arm]=v
    assert sums['free']['run']['draws']==sums['gqa']['run']['draws']
    assert all(sums['free']['run'][k]==sums['gqa']['run'][k] for k in ('steps','seed','params','batch','lr','device','n_eligible','n_skipped'))
    cl={}
    for q,(i,*_) in gold.items():
        if i not in cl:cl[i]=np.zeros(2)
        cl[i]+=[1,arms['free'][q][0][0]-arms['gqa'][q][0][0]]
    x=np.array(list(cl.values())); b=x[rng.integers(0,len(x),(10000,len(x)))].sum(1)
    ans=dict(fits=sums,cog_minus_gqa_em_pp_cluster_bootstrap95=(100*np.quantile(b[:,1]/b[:,0],[.025,.975])).tolist(),archive_sha256=sha(archive.read_bytes()),exact_overlap=dict(dev_titles_in_train=len(same_titles),dev_paragraphs_in_train=len(same_ctx)),archive_records=sorted(complete_expected))
    (out/'VERIFIED.json').write_text(json.dumps(ans,indent=2)+'\n')
    print(json.dumps(ans,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('data','mapping','archive','out'):p.add_argument(n,type=Path)
    a=p.parse_args();torch.set_num_threads(2);a.out.mkdir(exist_ok=True,parents=True);verify(a.data,a.mapping,a.archive,a.out)
