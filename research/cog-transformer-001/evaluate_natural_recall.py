"""Natural question/answer candidate scoring at controlled evidence distance.
Uses SQuAD dev questions/passages, held-out WikiText distractors. Not instruction QA.
"""
import argparse, hashlib, json, random
from pathlib import Path
import torch
from torch.nn import functional as F
from model import Model,Config,GQA
from train import load

def sha(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def panel(squad,test,n,seed=601):
    rng=random.Random(seed)
    rows=[]
    for article in json.loads(Path(squad).read_text())["data"]:
        for passage in article["paragraphs"]:
            context=passage["context"].encode()
            for qa in passage["qas"]:
                answer=qa["answers"][0]["text"].encode()
                if 3<=len(answer)<=32 and answer.isascii() and answer.lower() in context.lower():
                    rows.append((article["title"],qa["id"],context,qa["question"].encode(),answer))
    rng.shuffle(rows);out=[];titles=set()
    for title,qid,context,question,answer in rows:
        if title in titles:continue
        negatives=list(dict.fromkeys(r[4] for r in rows if r[0]!=title and len(r[4])==len(answer) and r[4].lower()!=answer.lower() and r[4].lower() not in context.lower() and r[4].lower() not in question.lower()))
        if len(negatives)<3:continue
        candidates=[answer]+rng.sample(negatives,3);rng.shuffle(candidates)
        eligible=[d for d in test if len(d)>=8192+len(context)+1 and all(c.lower() not in d.lower() for c in candidates)]
        if not eligible:continue
        doc=rng.choice(eligible);offset=rng.randrange(len(doc)-8192-len(context))
        noise=doc[offset:offset+8192+len(context)]
        out.append((qid,title,context,question,candidates,candidates.index(answer),noise))
        titles.add(title)
        if len(out)==n:break
    if len(out)!=n:raise ValueError(f"only {len(out)} eligible QA cases")
    return out

def tensor(raw,device):return torch.tensor(list(raw),dtype=torch.long,device=device)[None]

def clear_bank(model,state):
    layers,last=state;layers=list(layers)
    for i,block in enumerate(model.blocks):
        if isinstance(block,GQA) and block.mode in ("assisted","fifo"):
            st=dict(layers[i]);st["bank"]=();layers[i]=st
    return tuple(layers),last

@torch.no_grad()
def candidate_scores(model,history,question,candidates,device,remove=False):
    _,state=model(tensor(history,device),carry=True)
    if remove:state=clear_bank(model,state)
    prompt=b"\nQuestion: "+question+b"\nAnswer: "
    out,state=model(tensor(prompt,device),state,True)
    scores=[]
    for c in candidates:
        target=tensor(c,device)
        more,_=model(target[:,:-1],state,True)
        logits=torch.cat((out[:,-1:],more),1)
        scores.append(float(-F.cross_entropy(logits.flatten(0,1),target.flatten(),reduction="sum")))
    return scores

def main():
    p=argparse.ArgumentParser();p.add_argument("--squad",required=True);p.add_argument("--test",required=True)
    p.add_argument("--checkpoint");p.add_argument("--train");p.add_argument("--valid")
    p.add_argument("--out",required=True);p.add_argument("--device",default="cpu")
    p.add_argument("--examples",type=int,default=32);p.add_argument("--panel-only",action="store_true")
    a=p.parse_args()
    test=load(a.test,8192)[0];cases=panel(a.squad,test,a.examples)
    manifest=[{"id":qid,"title":title,"answer_bytes":len(cs[0]),"correct_index":ix,"context_sha256":hashlib.sha256(ctx).hexdigest(),"distractor_sha256":hashlib.sha256(noise).hexdigest(),"candidate_sha256":[hashlib.sha256(c).hexdigest() for c in cs]} for qid,title,ctx,q,cs,ix,noise in cases]
    receipt={"scope":"natural SQuAD four-option likelihood diagnostic; distractor placement constructed; not standard SQuAD accuracy or contamination-free QA","squad_sha256":sha(a.squad),"test_sha256":sha(a.test),"panel":manifest,"rows":[]}
    path=Path(a.out);path.write_text(json.dumps(receipt,indent=2))
    if a.panel_only:
        print(json.dumps({"examples":len(cases),"unique_titles":len({x[1] for x in cases}),"squad_sha256":receipt["squad_sha256"],"test_sha256":receipt["test_sha256"]}));return
    if not all((a.checkpoint,a.train,a.valid)):raise ValueError("trained checkpoint and training corpus required")
    saved=torch.load(a.checkpoint,map_location="cpu",weights_only=True);cfg=saved["config"]
    if sha(a.train)!=cfg["train_sha256"] or sha(a.valid)!=cfg["valid_sha256"]:raise ValueError("checkpoint corpus mismatch")
    here=Path(__file__).resolve().parent
    for rel,expected in cfg["source_sha256"].items():
        if sha(here.parent/rel)!=expected:raise ValueError("checkpoint source mismatch")
    train,valid,heldout=(load(p,4096) for p in (a.train,a.valid,a.test))
    if train[1]&valid[1] or train[1]&heldout[1] or valid[1]&heldout[1]:raise ValueError("split overlap")
    device=torch.device(a.device);model=Model(Config(**cfg["model_config"])).to(device);model.load_state_dict(saved["model"]);model.eval()
    receipt.update(mode=cfg["model_config"]["mode"],seed=cfg["seed"],checkpoint_step=saved["step"],training_bytes=saved["seen"],checkpoint_sha256=sha(a.checkpoint))
    for distance in (128,1024,2048,4096,8192):
        for qid,title,ctx,q,cs,ix,noise in cases:
            filler=noise[len(ctx):len(ctx)+distance]
            evidence=ctx+filler;control=noise[:len(ctx)]+filler
            # Same question, distractor suffix, byte count and candidate order in both conditions.
            row={"id":qid,"distractor_bytes":distance,"actual_answer_to_question_bytes":len(evidence)-(evidence.lower().rfind(cs[ix].lower())+len(cs[ix])),"correct_index":ix,"evidence":candidate_scores(model,evidence,q,cs,device),"no_evidence":candidate_scores(model,control,q,cs,device)}
            if cfg["model_config"]["mode"] in ("hybrid_assisted","hybrid_assisted_hard","hybrid_fifo"):
                row["archive_removed"]=candidate_scores(model,evidence,q,cs,device,True)
            receipt["rows"].append(row)
        subset=[x for x in receipt["rows"] if x["distractor_bytes"]==distance]
        def metrics(key):
            return {"accuracy":sum(max(range(4),key=lambda i:r[key][i])==r["correct_index"] for r in subset)/len(subset),"mean_margin_nats":sum(r[key][r["correct_index"]]-max(x for i,x in enumerate(r[key]) if i!=r["correct_index"]) for r in subset)/len(subset)}
        summary={k:metrics(k) for k in ("evidence","no_evidence","archive_removed") if k in subset[0]}
        receipt.setdefault("summary",{})[str(distance)]=summary
        print(json.dumps({"distance":distance,"summary":summary}),flush=True);path.write_text(json.dumps(receipt,indent=2))
if __name__=="__main__":main()
