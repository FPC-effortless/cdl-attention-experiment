import argparse,json,time
from pathlib import Path
import torch
import run as r

def inject(m,state,keys,codes,wrong=False,irrelevant=False):
    ns,ctx=r.clone(state);layers=list(ns[0])
    for i,(fast,mem) in enumerate(layers):
        payload=m.base.payload_map[i](torch.nn.functional.one_hot(torch.tensor(codes),8).float()).tanh()
        for side,key in enumerate(keys):mem[side,(key+1)%8 if irrelevant else key]=payload[side]
        layers[i]=fast,mem
    return (layers,*ns[1:]),ctx

def one(root,out,arm,seed):
    start=time.monotonic();cpu=time.process_time()
    m,old,receipt=r.load_terminal(root,arm,seed);hook=r.RoutingIntervention(m)
    corpus=r.ds.Corpus(root/'corpus','dev');rows=[]
    for panel in old['panels']:
        for original in panel['rows'][:4]:
            x,y,lab,q=r.ds.pair(original['seed'],corpus,panel['length'],panel['task'],panel['held'])
            _,hist,_,_=hook.run(x[:,:-q])
            zwhole,_,_,_=hook.run(x[:,-q:],hist)
            _,st,_,_=hook.run(x[:,-q:-1],hist)
            keys=lab[:,-1,1].tolist();codes=[]
            for side,key in enumerate(keys):
                idx=((lab[side,:,0]==1)&(lab[side,:,1]==key)).nonzero().flatten()
                assert len(idx)
                codes.append(int(lab[side,idx[-1],2]))
            wrong=[1-c if panel['task']=='scope' else (c+1)%8 for c in codes]
            final=x[:,-1:];qlab=lab[:,-1:].clone()
            states={'native':(st,()),'query_corrected':(st,(0,1)),
                    'gold_natural_routing':(inject(m,st,keys,codes),()),
                    'gold_corrected_routing':(inject(m,st,keys,codes),(0,1)),
                    'wrong_payload_corrected_routing':(inject(m,st,keys,wrong),(0,1)),
                    'irrelevant_row_corrected_routing':(inject(m,st,keys,codes,irrelevant=True),(0,1))}
            measures={}
            for name,(state,fields) in states.items():
                z,_,_,_=hook.run(final,state,qlab,fields);measures[name]=r.scored(z,y)
            rows.append({'arm':arm,'seed':seed,'episode':original['seed'],'task':panel['task'],'length':panel['length'],'held':panel['held'],'target':y.tolist(),'keys':keys,'codes':codes,'historical_pred':original['pred'],'unsplit_query_pred':zwhole.argmax(-1).tolist(),'measures':measures})
    hook.close();result={'arm':arm,'seed':seed,'checkpoint_sha':receipt['sha256'],'runtime_seconds':time.monotonic()-start,'cpu_seconds':time.process_time()-cpu,'rows':rows}
    p=out/f'decode-{arm}-{seed}.json';p.write_text(json.dumps(result,indent=2));print(arm,seed,result['runtime_seconds'],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,default=Path('inputs'));p.add_argument('--out',type=Path,default=Path('results'));a=p.parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    with torch.inference_mode():
        for seed in r.ds.SEEDS:
            for arm in ('U','U_ctx'):one(a.inputs,a.out,arm,seed)

if __name__=='__main__':main()
