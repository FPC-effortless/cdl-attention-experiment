"""Direct same-machine end-to-end profiling, without evaluator or caches."""
import argparse,json,sys,time,resource
from pathlib import Path
import numpy as np
import torch
from pretrained import Encoder,Heads,base
FOLLOW=Path('../cog-real-relations-002/dwie-benchmark/cog-real-relations-002')
sys.path.insert(0,str(FOLLOW.resolve()))
from evidence import Readout,make_features,logits
from train import groups,predicted,tokens_id

def minilm_setup(n,seed,fit):
    enc=Encoder()
    mod=Heads(n,enc.dim,seed).eval()
    mod.load_state_dict(torch.load(f'head-{seed}.pt',weights_only=True))
    return enc,mod,fit['fits'][str(seed)]['test']['threshold']

def cog_setup(n,seed):
    mod=base.Model('local',n).eval()
    mod.load_state_dict(torch.load(base.ROOT.parent.parent/f'local-{seed}.pt',weights_only=True,map_location='cpu'))
    res=Readout(n).eval()
    res.load_state_dict(torch.load(FOLLOW/f'endpoints-{seed}.pt',weights_only=True))
    cut=json.loads((FOLLOW/f'fit-{seed}.json').read_text())['endpoints']['test']['threshold']
    return mod,res,cut

@torch.inference_mode()
def do_minilm(setup,words,ends):
    enc,mod,cut=setup
    v,_=enc(words)
    z,y=mod(v.half().float()[None]); g=groups(predicted(y.argmax(-1)[0].numpy(),len(words)),words)
    m=mod.pairs(z[0],g).sigmoid()
    result=[(a,b,r) for a,b,r in (m>=cut).nonzero().tolist() if a!=b]
    return len(g),len(result)

@torch.inference_mode()
def do_cog(setup,words,ends):
    mod,res,cut=setup
    z,y=mod(torch.from_numpy(tokens_id(words))[None])
    g=groups(predicted(y.argmax(-1)[0].numpy(),len(words)),words)
    n=len(g)
    if n<2:return n,0
    ij=torch.cartesian_prod(torch.arange(n),torch.arange(n))
    ij=ij[ij[:,0]!=ij[:,1]]
    h,ctx,near,far=make_features(mod,z[0],g,ends,plan=False)
    s=logits(mod,res,(None,h,ctx,near,far,None,None),ij,'endpoints').sigmoid()
    a,r=(s>=cut).nonzero().T
    rows=[(pair[0],pair[1],k) for pair,k in zip(ij[a].tolist(),r.tolist())]
    return n,len(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=['minilm','cog','paired'],default='paired')
    a=p.parse_args();torch.set_num_threads(1)
    data=json.loads((base.ROOT/'re2docred_test_re.json').read_text())
    fit=json.loads(Path('RESULTS.json').read_text());n=len(fit['relation_codes']);seed=107
    rows=[]
    for d in data:
        ends=np.cumsum([len(s) for s in d['sents']]).tolist()
        words=[w for s in d['sents'] for w in s]
        rows.append((len(words),d['title'],words,ends))
    rows.sort(key=lambda q:q[:2])
    setups={}
    if a.arm in ('minilm','paired'):
        setups['minilm']=(minilm_setup(n,seed,fit),do_minilm)
    if a.arm in ('cog','paired'):
        setups['cog']=(cog_setup(n,seed),do_cog)
    out={}
    for q,ids in enumerate(np.array_split(np.arange(len(data)),4)):
        pick=[rows[int(k)] for k in np.linspace(ids[0],ids[-1],12).round().astype(int)]
        for s,f in setups.values():
            for _,_,w,e in pick[::4]:f(s,w,e)
        times={k:[] for k in setups};pairs={k:[] for k in setups}
        for repeat in range(3):
            for i,(_,__,w,e) in enumerate(pick):
                for k in (list(setups) if (repeat+i)%2 else list(reversed(setups))):
                    s,f=setups[k];t=time.perf_counter_ns();n,_=f(s,w,e)
                    times[k].append((time.perf_counter_ns()-t)/1e6);pairs[k].append(n*(n-1))
        out[q]={'tokens':[pick[0][0],pick[-1][0]],'docs':len(pick),'repetitions':3,
                'models':{k:{'median_ms':float(np.median(t)),'p95_ms':float(np.quantile(t,.95)),
                             'median_ordered_pairs':float(np.median(pairs[k]))} for k,t in times.items()}}
    result={'arm':a.arm,'seed':seed,'batch':1,'thread':1,'quantiles':out,
            'process_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    Path(f'PROFILE-{a.arm}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
