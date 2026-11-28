"""Trace paired source roles and native query choices on frozen checkpoints."""
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"cog-source-recombination-012"))
from recombine import data, format_episode, parity, ids, build_model

@torch.inference_mode()
def records(model, rows):
    result=[]
    for start in range(0,len(rows),12):
        group=rows[start:start+12]
        examples=[format_episode(w,f) for w,f in group]
        histories=[r[j][0].split("What code")[0] for r in examples for j in (0,2)]
        split=histories[0].rindex(". ",0,-2)+6
        assert all(h[split:split+2]==": " for h in histories)
        _,state,_=model(ids([h[:split] for h in histories]),features=True)
        def contrast(s):
            bg=s[0][0][1][:,8:].flatten(1)
            return (bg[::2]-bg[1::2]).numpy().copy()
        early=contrast(state)
        _,state,_=model(ids([h[split:] for h in histories]),state=state,features=True)
        late=contrast(state)
        guesses=[]; shifts=None
        for q in (0,1):
            qs=["What code"+r[j+q][0].split("What code")[1] for r in examples for j in (0,2)]
            logits=model(ids(qs),state=state,features=True)[0][:,-1]
            if q==0:
                paired_logits=logits.reshape(len(group),2,-1)
                new=[r[0][1] for r in examples]; old=[r[2][1] for r in examples]
                gaps=paired_logits[np.arange(len(group)),:,new]-paired_logits[np.arange(len(group)),:,old]
                shifts=gaps.tolist()
            guesses.append(logits.argmax(-1).reshape(-1,2).numpy()-48)
        pred=np.stack(guesses,2).reshape(-1,4)
        for i,(w,f) in enumerate(group):
            result.append((early[i],late[i],pred[i],[v-48 for _,v in examples[i]],shifts[i]))
    return result

def trace(seed,fold,previous,scale=None):
    model=build_model("C",seed,scale or "1m")
    if scale:
        with zipfile.ZipFile(previous) as z: raw=z.read("matched_data_weights.pt")
        old=None
    else:
        raw=(previous/"weights"/f"C-{seed}-{fold}.pt").read_bytes()
        old=json.loads((previous/"results"/f"C-{seed}-{fold}.json").read_text())
        assert hashlib.sha256(raw).hexdigest()==old["weights_sha"]
    model.load_state_dict(torch.load(io.BytesIO(raw),weights_only=True));model.eval()
    train,held=data(seed)
    practiced=lambda w,f: parity(w,f)==int(fold=="odd")
    training=[(w,f) for w in train for f in range(4) if practiced(w,f)]
    test=[(w,f) for w in held for f in range(4)]
    ref=records(model,training);targets=records(model,test)
    # Fit a paired trust-minus-rumor direction with equal family weighting.
    # Omit the entire tested source family even if it was practiced for another name.
    basis={}
    for stage in (0,1):
        means=[np.mean([r[stage] for (_,f),r in zip(training,ref) if f==family],axis=0) for family in range(4)]
        for family in range(4):
            basis[stage,family]=np.mean([m for j,m in enumerate(means) if j!=family],axis=0)
    pred=np.stack([r[2] for r in targets]).reshape(-1,4,4)
    if old:assert np.array_equal(pred,np.array(old["fresh_facts"]).reshape(pred.shape))
    # Ask the identical two questions immediately before the revision.
    before=[]
    with torch.inference_mode():
        for start in range(0,len(held),12):
            prompts=[]
            for w in held[start:start+12]:
                for sentence,_ in format_episode(w,0)[:2]:
                    history,question=sentence.split("What code")
                    prompts.append(history.rsplit(". ",2)[0]+". What code"+question)
            before.extend((model(ids(prompts))[:,-1].argmax(-1).reshape(-1,2)-48).tolist())
    output=[]
    for i,((w,f),(early,late,p,y,gaps)) in enumerate(zip(test,targets)):
        natural=p==y
        aliases=[j for j in range(4) if practiced(w,j)]
        donor=any(np.array_equal(pred[i//4,j],[v-48 for _,v in format_episode(w,j)]) for j in aliases)
        category="practiced" if practiced(w,f) else "success" if natural.all() else "eligible" if donor else "unresolved"
        def cosine(x,k):
            b=basis[k,f]
            return float(np.dot(x,b)/max(1e-15,np.linalg.norm(x)*np.linalg.norm(b)))
        output.append(dict(world=i//4,family=f,group=category,source=cosine(early,0),record=cosine(late,1),
                           target_logit_gaps=gaps,before=before[i//4],prediction=p.tolist(),truth=y))
    return dict(seed=seed,fold=fold,sha256=hashlib.sha256(raw).hexdigest(),parameters=sum(p.numel() for p in model.parameters()),rows=output)
if __name__=="__main__":
    seed,fold,weights,out,*size=sys.argv[1:]
    torch.set_num_threads(1)
    Path(out).write_text(json.dumps(trace(int(seed),fold,Path(weights),*size),separators=(",",":")))
