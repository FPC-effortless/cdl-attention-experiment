"""Independently check BUILD-005 custody, matched budget, and official outcomes."""
import argparse,json,zipfile,re
from pathlib import Path
import numpy as np
import torch
from official_drop import get_metrics
from reader import split,sha,confirm,QUOREF_SHA

def verify(q,m,z,out,screen):
    assert sha(q.read_bytes())==QUOREF_SHA
    assert sha(m.read_bytes())=='809152a4e09cf3fed5be2e3679a21dca3c1b33d652e3f312a2a8d99182741772'
    pars=[(i,pa) for i,d in enumerate(split(q,'dev')) for pa in d['paragraphs']]
    refs={qa['id']:(i,j,p['context'],tuple(r['text'] for r in qa['answers'])) for j,(i,p) in enumerate(pars) for qa in p['qas']}
    mm=json.loads(m.read_text()); excluded=set(json.loads(screen.read_text()))
    assert len(refs)==2418 and sum(i in excluded for i,*_ in refs.values())==102
    info={}; records={}
    out.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(z) as a:
        assert a.testzip() is None and a.read('EXIT').strip()==b'0'
        pre=json.loads(a.read('pretrained/PRETRAIN.json'))
        assert pre['free']['draws']==pre['gqa']['draws']
        for arm in ['free','gqa']:
            prepath=f'pretrained/{arm}-17.pt'; path=f'results/{arm}-17.pt'
            b=a.read(prepath); w=a.read(path)
            for file,data in [(prepath,b),(path,w)]:
                f=out/file; f.parent.mkdir(exist_ok=True)
                f.write_bytes(data)
            c=torch.load(out/prepath,weights_only=True,map_location='cpu')
            r=torch.load(out/path,weights_only=True,map_location='cpu')
            assert c['run']==pre[arm] and c['config']==r['config']
            assert c['run']['targets']==6144000 and c['run']['params']==1698528
            assert c['run']['steps']==r['run']['steps']==2400 and r['run']['seed']==c['run']['seed']==17
            assert r['run']['phase']=='matched-pretrained' and r['run']['pretrain_sha256']==sha(b)
            assert c['run']['arm']==r['run']['arm']==arm and not (c['run']['smoke'] or r['run']['smoke'])
            assert all(torch.isfinite(t).all() for t in list(c['model'].values())+list(r['reader'].values()))
            assert sum(t.numel() for t in r['reader'].values())==1717250
            assert r['run']['draws']=='f5dfe24c20790c3918c55675785dded800dd153787aeade870fe57e21ab5a162'
            assert json.loads(a.read(f'results/{arm}-17.started.json'))['step']==1
            saved=json.loads(a.read(f'results/{arm}-dev.summary.json'))
            assert saved['checkpoint_sha256']==sha(w) and saved['scoring_device']=='cuda'
            rr=[json.loads(l) for l in a.read(f'results/{arm}-dev.jsonl').splitlines()]
            assert len(rr)==len(refs)==len(set(x['id'] for x in rr)) and {x['id'] for x in rr}==set(refs)
            scores={}
            for x in rr:
                j=x['id']; i,k,doc,gold=refs[j]
                u=mm[j]; ua,up=pars[u['paragraph']]
                assert (i,k)==(x['article'],x['paragraph']) and ua==u['article']!=i
                vv=[]
                for key,s in [('correct',doc),('unrelated',up['context'])]:
                    pred=x[key]
                    lo,hi=pred['start'],pred['end']
                    assert 0<=lo<hi<=len(s) and s[lo:hi]==pred['answer']
                    vv.append(get_metrics(s[lo:hi],gold) if gold[0].strip() else (0,0))
                assert np.allclose(vv,x['scores'])
                scores[j]=vv
            def summary(keys):
                v=np.array([scores[x] for x in keys]);return dict(n=len(v),exact=v[:,:,0].sum(0).astype(int).tolist(),means=v.mean(0).tolist())
            full=summary(refs)
            screened=summary([j for j,(i,*_) in refs.items() if i not in excluded])
            assert np.allclose(full['means'],saved['scores']['all']['mean_scores'])
            info[arm]=dict(full=full,screened=screened,pretrain=c['run'],qa=r['run'],p50_ms=saved['p50_ms'],p95_ms=saved['p95_ms'],reader_sha256=sha(w))
            records[arm]=scores
    groups={}
    for j,(i,*_) in refs.items():
        groups.setdefault(i,[]).append(records['free'][j][0][0]-records['gqa'][j][0][0])
    g=np.array([(sum(vals),len(vals)) for vals in groups.values()])
    rng=np.random.default_rng(17); draws=g[rng.integers(0,len(g),(10000,len(g)))].sum(1)
    result=dict(archive_sha256=sha(z.read_bytes()),arms=info,masked_dev_article_count=len(excluded),cog_minus_gqa_em_pp_95_cluster=np.quantile(100*draws[:,0]/draws[:,1],[.025,.975]).tolist())
    (out/'VERIFIED.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['data','mismatch','archive','out','screen']:p.add_argument(name,type=Path)
    v=p.parse_args();torch.set_num_threads(2);verify(v.data,v.mismatch,v.archive,v.out,v.screen)
