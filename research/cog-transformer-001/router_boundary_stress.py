"""Controlled router boundary perturbation using real model activations.
No synthetic training or quality claim. Pass a matching checkpoint when available.
"""
import argparse, hashlib, inspect, json, random, textwrap, types
from pathlib import Path
import torch
from torch.nn import functional as F
from model import GQA, Model, Config, build
from train import load,batch

def patched(method, callback):
    src=textwrap.dedent(inspect.getsource(method))
    needle='            ids = score.topk(n,dim=-1).indices'
    # dedent removes four spaces from the method body.
    needle='        ids = score.topk(n,dim=-1).indices'
    if src.count(needle)!=1:raise ValueError("routing source changed")
    ns=dict(method.__globals__)|{"intercept":callback}
    exec(src.replace(needle,'        score = intercept(self,score,n)\n'+needle),ns)
    return ns[method.__name__]

def sha(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def install(model,fn):
    old=[]
    for i,b in enumerate(model.blocks):
        if isinstance(b,GQA) and b.mode=="assisted":
            old.append((b,b.recall_attention));b.recall_attention=types.MethodType(fn,b)
    return old

def restore(old):
    for b,fn in old:b.recall_attention=fn

@torch.no_grad()
def stress(model,x):
    methods={"hard":GQA.recall_attention_hard,"fade":GQA.recall_attention}
    rows=[]
    layer={id(b):i for i,b in enumerate(model.blocks)}
    for policy,method in methods.items():
        calls={};best={}
        def capture(b,score,n):
            i=layer[id(b)];call=calls.get(i,0);calls[i]=call+1
            if score.size(-1)<=n:return score
            vals,ids=score.topk(n+1,dim=-1)
            margins=vals[...,n-1]-vals[...,n]
            token=int(margins[0].argmin());gap=float(margins[0,token])
            if i not in best or gap<best[i]["gap"]:
                best[i]={"layer":i,"call":call,"token_in_call":token,"gap":gap,"a":int(ids[0,token,n-1]),"b":int(ids[0,token,n]),"center":float((vals[0,token,n-1]+vals[0,token,n])/2)}
            return score
        old=install(model,patched(method,capture))
        try:model(x)
        finally:restore(old)
        if not best:raise ValueError("no competed boundary in real input")
        # Independently challenge every attention layer, not just the luckiest one.
        for target in best.values():
            def replay(eps):
                calls.clear();observed=[]
                def perturb(b,score,n):
                    i=layer[id(b)];call=calls.get(i,0);calls[i]=call+1
                    if i!=target["layer"] or call!=target["call"]:return score
                    score=score.clone();t=target["token_in_call"];a=target["a"];b=target["b"];c=target["center"]
                    score[0,t,a]=c+eps;score[0,t,b]=c-eps
                    observed.append((float(score[0,t,a]),float(score[0,t,b]),score[0,t].topk(n).indices.tolist()))
                    return score
                old=install(model,patched(method,perturb))
                try:y=model(x).float()
                finally:restore(old)
                if len(observed)!=1:raise RuntimeError("perturbation not applied exactly once")
                return y,observed[0]
            for eps in (1e-7,1e-6,1e-5,1e-4):
                yp,p=replay(eps);ym,m=replay(-eps)
                actual=max(abs(p[0]-m[0]),abs(p[1]-m[1]))
                diff=float((yp-ym).abs().max())
                row={"policy":policy,**target,"requested_epsilon":eps,"actual_score_linf":actual,"selected_plus":p[2],"selected_minus":m[2],"membership_swapped":set(p[2])!=set(m[2]),"logit_linf":diff,"observed_ratio":diff/actual if actual else None,"argmax_mismatches":int(yp.argmax(-1).ne(ym.argmax(-1)).sum())}
                rows.append(row);print(json.dumps(row),flush=True)
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--train",required=True);p.add_argument("--valid",required=True);p.add_argument("--out",required=True)
    p.add_argument("--checkpoint");p.add_argument("--seed",type=int,default=17);p.add_argument("--context",type=int,default=4096);a=p.parse_args()
    torch.set_num_threads(2)
    train,valid=load(a.train,a.context),load(a.valid,a.context)
    if train[1]&valid[1]:raise ValueError("split overlap")
    if a.checkpoint:
        saved=torch.load(a.checkpoint,map_location="cpu",weights_only=True);cfg=saved["config"]
        if sha(a.train)!=cfg["train_sha256"] or sha(a.valid)!=cfg["valid_sha256"]:raise ValueError("corpus mismatch")
        here=Path(__file__).resolve().parent
        for rel,expected in cfg["source_sha256"].items():
            if sha(here.parent/rel)!=expected:raise ValueError("source mismatch: "+rel)
        model=Model(Config(**cfg["model_config"]));model.load_state_dict(saved["model"]);step=saved["step"]
    else:
        model=build("hybrid_assisted",seed=a.seed);opt=torch.optim.AdamW(model.parameters(),lr=3e-4,foreach=False,fused=False)
        x,y=batch(train,random.Random(a.seed),a.context,1,torch.device("cpu"))
        loss=F.cross_entropy(model(x).flatten(0,1),y.flatten());loss.backward();opt.step();step=1
    model.eval()
    x,_=batch(valid,random.Random(83),a.context,1,torch.device("cpu"))
    rows=stress(model,x)
    receipt={"scope":"empirical local sensitivity, not global Lipschitz proof","checkpoint_step":step,"checkpoint_sha256":sha(a.checkpoint) if a.checkpoint else None,"validation_window_sha256":hashlib.sha256(bytes(x[0].tolist())).hexdigest(),"rows":rows}
    Path(a.out).write_text(json.dumps(receipt,indent=2))
    if not any(r["membership_swapped"] for r in rows if r["policy"]=="fade"):raise RuntimeError("no actual fade boundary swap exercised")
if __name__=="__main__":main()
