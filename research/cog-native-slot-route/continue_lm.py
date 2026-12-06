"""Matched continuation for the original native LM and slot-router arm.

Use independently audited JSONL splits: each row contains stable id and text.
Check provenance/near-duplicates before launch; code checks IDs and exact text.
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F
from checkpoint_adapter import load_reference, sha
from slot_route import install, set_mix, stream

TOKENIZER_SHA="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"

def read_docs(path,tok):
    docs={}
    hashes=set()
    for line in path.open():
        row=json.loads(line)
        ident,text=str(row["id"]),row["text"]
        digest=hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()
        if ident in docs or digest in hashes or not text.strip():
            raise ValueError(f"Duplicate or empty source: {ident}")
        docs[ident]=tok.encode(text).ids
        hashes.add(digest)
    return docs,hashes

def loss(z,y):
    return F.cross_entropy(z.flatten(0,1).float(),y.flatten())

def gpu_sync():
    torch.cuda.synchronize()

def main(a):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no CPU substitute")
    if a.steps<300 or a.length<128 or a.batch<1:
        raise ValueError("Invalid continuation budget")
    manifest=json.loads(a.manifest.read_text())
    if not manifest.get("document_split_provenance") or manifest.get("tokenizer")!="gpt2":
        raise ValueError("Missing audited input provenance")
    if sha(a.tokenizer)!=TOKENIZER_SHA or any(sha(getattr(a,k))!=manifest[k]["sha256"] for k in ("train","dev")):
        raise ValueError("Input identity mismatch")
    tok=Tokenizer.from_file(str(a.tokenizer))
    train,trhash=read_docs(a.train,tok); dev,devhash=read_docs(a.dev,tok)
    if train.keys() & dev.keys() or trhash & devhash:
        raise ValueError("Train and development documents overlap")
    pool=[v for v in train.values() if len(v)>a.length]
    evals=[(k,v[-a.length-1:]) for k,v in dev.items() if len(v)>a.length]
    if len(pool)<50 or len(evals)<50:
        raise ValueError("Need at least 50 distinct eligible documents per split")
    rng=np.random.default_rng(a.seed)
    indices=rng.integers(len(pool),size=(a.steps,a.batch))
    starts=[[int(rng.integers(len(pool[j])-a.length)) for j in row] for row in indices]
    draws=np.stack([indices,starts]).astype("<i8")
    receipt=hashlib.sha256(draws.tobytes()).hexdigest()
    a.out.mkdir(parents=True,exist_ok=False)
    for arm in ("native","slot_route"):
        torch.manual_seed(a.seed)
        model,source=load_reference(a.checkpoint)
        assert model.core.emb.num_embeddings==50257
        model=install(model).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
        gpu_sync();t=time.perf_counter()
        for i,(row,offsets) in enumerate(zip(indices,starts,strict=True),1):
            mix=min(1.,2.*i/a.steps) if arm=="slot_route" else 0.
            set_mix(model,mix)
            x=torch.tensor([pool[j][off:off+a.length+1] for j,off in zip(row,offsets,strict=True)],device="cuda")
            opt.zero_grad(set_to_none=True)
            err=loss(model(x[:,:-1]),x[:,1:])
            err.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if i==1 or i%50==0 or i==a.steps:
                print(arm,i,float(err.detach()),flush=True)
        gpu_sync(); train_seconds=time.perf_counter()-t
        model.eval()
        scores=[]
        with torch.inference_mode():
            for ident,ids in evals:
                x=torch.tensor([ids],device="cuda")
                cut=a.length//2; tail=max(16,a.length//8)
                _,carry=stream(model,x[:,:cut])
                continued,_=stream(model,x[:,cut:-1],carry)
                reset,_=stream(model,x[:,cut:-1])
                # Only identical late targets are scored on both paths.
                y=x[:,-tail:]
                scores.append(dict(id=ident,carried_nats=float(loss(continued[:,-tail:],y)),
                                   reset_nats=float(loss(reset[:,-tail:],y))))
        out=dict(arm=arm,source=source,manifest=manifest,draws_sha256=receipt,
                 steps=a.steps,seed=a.seed,tokens=a.steps*a.batch*a.length,train_seconds=train_seconds,
                 hardware=torch.cuda.get_device_name(),slot_mix=mix,dev_scores=scores)
        tmp=a.out/f"{arm}.tmp"
        torch.save(dict(model=model.state_dict(),**out),tmp)
        save=tmp.with_suffix(".pt")
        tmp.replace(save)
        out["weights_sha256"]=sha(save)
        (a.out/f"{arm}.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("checkpoint","tokenizer","train","dev","manifest","out"):p.add_argument(k,type=Path)
    for k,v in dict(steps=1200,length=256,batch=4,seed=17).items():p.add_argument("--"+k,type=int,default=v)
    main(p.parse_args())
