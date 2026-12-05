from pathlib import Path
import json, time
import numpy as np
import torch
from evidence import Model,Readout,logits,make_features,groups,predicted
from train import ROOT,tokens_id

@torch.inference_mode()
def request(model,head,row,arm,cut):
    st=time.perf_counter_ns()
    words=[w for ss in row['sents'] for w in ss]
    x=torch.from_numpy(tokens_id(words))[None]
    e,t=model(x)
    g=groups(predicted(t.argmax(-1)[0].numpy(),len(words)),words)
    n=len(g)
    if n>=2:
        if arm=='base':
            v=model.pairs(e[0],g).sigmoid()
            a,b,r=(v>=cut).nonzero().T
            rows=[(x,y,z) for x,y,z in zip(a.tolist(),b.tolist(),r.tolist()) if x!=y]
        else:
            ix=torch.cartesian_prod(torch.arange(n),torch.arange(n))
            ix=ix[ix[:,0]!=ix[:,1]]
            end=np.cumsum([len(s) for s in row['sents']]).tolist()
            h,c,near,far=make_features(model,e[0],g,end,plan=arm!="endpoints")
            v=logits(model,head,(None,h,c,near,far,None,None),ix,arm).sigmoid()
            a,r=(v>=cut).nonzero().T
            rows=[(pair[0],pair[1],z) for pair,z in zip(ix[a].tolist(),r.tolist())]
    return (time.perf_counter_ns()-st)/1e6,n

def main():
    torch.set_num_threads(1)
    seed=107
    arms=['base','endpoints','near','far']
    fits=json.loads(Path(f'fit-{seed}.json').read_text())
    data=json.loads((ROOT/'re2docred_test_re.json').read_text())
    arr=sorted([(sum(map(len,d['sents'])),idx) for idx,d in enumerate(data)])
    models={}
    model=Model('local',96).eval();model.load_state_dict(torch.load(f'../cog-real-relations/local-{seed}.pt',weights_only=True))
    for arm in arms:
        head=None
        if arm!='base':
            head=Readout(96).eval();head.load_state_dict(torch.load(f'{arm}-{seed}.pt',weights_only=True))
        models[arm]=(head,fits[arm]['test']['threshold'])
    out={}
    for q,indices in enumerate(np.array_split(np.arange(len(arr)),4)):
        selected=[arr[int(round(j))] for j in np.linspace(indices[0],indices[-1],25)]
        result={a:[] for a in arms};entity=[]
        for a,(h,c) in models.items():
            for _,j in selected[::5]:request(model,h,data[j],a,c)
        for k in range(3):
            for i,(_,j) in enumerate(selected):
                offset=(i+k)%len(arms)
                for a in arms[offset:]+arms[:offset]:
                    h,c=models[a];v,n=request(model,h,data[j],a,c)
                    result[a].append(v)
                    if a=='base':entity.append(n)
        out[q]={'words':[selected[0][0],selected[-1][0]],'documents':25,
                'entity_pair_p50':float(np.median([n*(n-1) for n in entity])),
                'latency_ms':{a:{'p50':float(np.median(v)),'p95':float(np.quantile(v,.95))} for a,v in result.items()}}
    Path('PROFILE.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
