"""Complete student-only requests, with no pretrained import or teacher model."""
from pathlib import Path
import json,sys,time
import numpy as np
import torch
root=Path(__file__).resolve().parent.parent/'cog-real-relations-002/dwie-benchmark'
old=root/'cog-real-relations'
sys.path.insert(0,str(old));sys.path.insert(0,str(root/'cog-real-relations-002'))
from train import Model,groups,predicted,tokens_id
from evidence import Readout,make_features,logits

@torch.inference_mode()
def request(m,res,cut,ss):
    words=[w for s in ss for w in s]
    x=torch.from_numpy(tokens_id(words))[None]
    z,t=m(x);gs=groups(predicted(t.argmax(-1)[0].numpy(),len(words)),words)
    n=len(gs)
    if n<2:return n,[]
    ix=torch.cartesian_prod(torch.arange(n),torch.arange(n))
    ix=ix[ix[:,0]!=ix[:,1]]
    h,*_=make_features(m,z[0],gs,[len(words)],plan=False)
    p=logits(m,res,(None,h,None,None,None,None,None),ix,'endpoints').sigmoid()
    a,r=(p>=cut).nonzero().T
    return n,[(q[0],q[1],k) for q,k in zip(ix[a].tolist(),r.tolist())]

def main():
    torch.set_num_threads(1)
    seed=107; arms=('gold','distill','shuffled')
    mm=json.loads(Path('FITS.json').read_text())['seed_fits'][str(seed)]
    model=Model('local',64).eval()
    model.load_state_dict(torch.load(old/f'local-{seed}.pt',weights_only=True))
    h={}
    for a in arms:
        s=Readout(64).eval();s.load_state_dict(torch.load(f'{a}-{seed}.pt',weights_only=True))
        h[a]=(s,mm[a]['test']['threshold'])
    ds=json.loads((old/'upstream/dataset/re2docred_test_re.json').read_text())
    ds.sort(key=lambda z:(sum(map(len,z['sents'])),z['title']))
    out={}
    for q,ids in enumerate(np.array_split(np.arange(len(ds)),4)):
        pick=[ds[i]['sents'] for i in np.linspace(ids[0],ids[-1],12).round().astype(int)]
        times={a:[] for a in arms};mats={a:[] for a in arms}
        for a in arms:
            for ss in pick[::4]:request(model,*h[a],ss)
        for j in range(3):
            for k,ss in enumerate(pick):
                r=(j+k)%len(arms)
                for a in arms[r:]+arms[:r]:
                    st=time.perf_counter_ns(); n,p=request(model,*h[a],ss)
                    times[a].append((time.perf_counter_ns()-st)/1e6);mats[a].append(len(p))
        out[q]={'tokens':[sum(map(len,pick[0])),sum(map(len,pick[-1]))],
                'document_count':len(pick),'repeats':3,
                'profiles':{a:dict(p50_ms=float(np.median(times[a])),p95_ms=float(np.quantile(times[a],.95)),
                                  median_outputs=float(np.median(mats[a]))) for a in arms}}
    Path('PROFILE.json').write_text(json.dumps(dict(threads=1,batch_size=1,seed=seed,results=out),indent=2)+'\n')
if __name__=='__main__':main()
