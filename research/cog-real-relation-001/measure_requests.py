import json, platform, statistics, time
from pathlib import Path
import numpy as np
import torch
from train import Model,tokens_id,predicted,groups,ROOT

def timed(f):
    s=time.perf_counter_ns();v=f();return v,(time.perf_counter_ns()-s)/1e6

@torch.inference_mode()
def request(model,tokens,threshold):
    def get_tags():
        z,t=model(torch.from_numpy(encoded)[None])
        return z[0],t.argmax(-1)[0].numpy()
    encoded,t1=timed(lambda:tokens_id(tokens))
    (z,tags),t2=timed(get_tags)
    def pairs():
        gs=groups(predicted(tags,len(tokens)),tokens)
        scores=model.pairs(z,gs).sigmoid()
        inds=(scores>=threshold).nonzero()
        rows=[(int(a),int(b),int(r)) for a,b,r in inds.tolist() if a!=b]
        return len(gs),len(rows)
    counts,t3=timed(pairs)
    return [t1,t2,t3,t1+t2+t3],counts

def main():
    torch.set_num_threads(1)
    ds=json.loads((ROOT/'re2docred_test_re.json').read_text())
    tokens=[([w for s in row['sents'] for w in s],i) for i,row in enumerate(ds)]
    tokens.sort(key=lambda q:(len(q[0]),q[1]))
    picks=[]
    for block in np.array_split(np.arange(len(tokens)),4):
        picks.append([tokens[int(round(i))][0] for i in np.linspace(int(block[0]),int(block[-1]),25)])
    result={'device':'cpu','torch':torch.__version__,'platform':platform.platform(),'torch_threads':1,
            'columns':['hashed_input_ms','encode_and_tag_ms','group_score_and_materialize_ms','total_ms'],'arms':{}}
    models={};threshold={}
    for arm in ['local','attention']:
        m=json.loads(Path(arm+'-107.json').read_text())
        model=Model(arm,m['train_relation_types']).eval()
        model.load_state_dict(torch.load(arm+'-107.pt',weights_only=True,map_location='cpu'))
        models[arm]=model;threshold[arm]=m['test']['threshold'];result['arms'][arm]=[]
        for d in picks[1][:10]:request(model,d,threshold[arm])
    for docs in picks:
        by={a:[] for a in models}; counts={a:[] for a in models}
        for round_ in range(3):
            for i,d in enumerate(docs):
                for a in (tuple(models) if (round_+i)%2 else tuple(reversed(models))):
                    v,n=request(models[a],d,threshold[a]);by[a].append(v);counts[a].append(n)
        for a in models:
            q=np.array(by[a])
            result['arms'][a].append({'min_tokens':min(map(len,docs)),'max_tokens':max(map(len,docs)),'documents':25,'timings':len(q),
                'p50_ms':list(np.quantile(q,.5,axis=0)),'p95_ms':list(np.quantile(q,.95,axis=0)),
                'median_proposed_entities':float(np.median(np.array(counts[a])[:,0]))})
    Path('PROFILE.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
