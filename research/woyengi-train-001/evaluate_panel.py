"""Reviewer-only, all-terminal held-out byte-language evaluator.
No official TEST; do not reveal panel text or use evaluation for hyperparameter search.
"""
import argparse,collections,json,math,re
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from corpus import read,write,sha,require,verify_pack
from promote_candidate import validate_admitted_pack
from models import build,logits,parameters
from train import code_lock

def locked_runs(recipe_path,pack_root,campaign_path,runs_root):
    recipe=read(recipe_path);pack=read(Path(pack_root)/"manifest.json");campaign=read(campaign_path)
    require(recipe.get("status")=="APPROVED_FOR_RESEARCH_TRAINING" and pack.get("data_admission")=="APPROVED" and not pack.get("fixture"),"candidate pack forbidden")
    pack=verify_pack(pack_root,recipe_path)
    validate_admitted_pack(recipe_path,pack_root,pack)
    require(campaign.get("status")=="APPROVED" and campaign.get("recipe_sha256")==sha(recipe_path) and campaign.get("pack_sha256")==sha(Path(pack_root)/"manifest.json"),"campaign binding failed")
    require(campaign.get("code")==code_lock(),"source mismatch")
    root=Path(runs_root);expected={x["id"]:x for x in recipe["runs"]}
    require(len(expected)==len(recipe["runs"])==48,"invalid campaign roster")
    receipts={}
    for id,row in expected.items():
        require(re.fullmatch(r"[A-Za-z0-9_-]+",id) is not None,"invalid run ID")
        path=root/id;v=read(path/"terminal.json");lock=v["lock"]
        require(v["status"]=="TRAIN_BUDGET_COMPLETE_DEV_ONLY" and v["run_id"]==id and v["targets"]==pack["target_bytes"],"incomplete fit "+id)
        require(lock["campaign_sha256"]==sha(campaign_path) and lock["run_id"]==id and lock["code"]==campaign["code"],"run identity mismatch "+id)
        for k in ("recipe_sha256","pack_sha256","peak_lr","device","microbatch","threads","max_updates"):
            require(lock.get(k)==campaign.get(k),"campaign mismatch "+id+" "+k)
        order=Path(pack_root)/f'{row["recipe"]}-{row["seed"]}.npy'
        require(lock["order_sha256"]==sha(order),"run schedule mismatch "+id)
        require(sha(path/"model.safetensors")==v["weights_sha256"],"weight hash mismatch "+id)
        receipts[id]={"row":row,"path":path,"receipt":v,"receipt_sha256":sha(path/"terminal.json")}
    return recipe,pack,receipts

def panel_open(panel_root,manifest_path,context):
    root=Path(panel_root);m=read(manifest_path)
    require(m["context"]==context and m["panel_rows"]>0,"panel context/size mismatch")
    files={"panel.bin","panel_lengths.npy","panel_docs.npy"}
    require(set(m["panel_files"])==files,"panel files mismatch")
    for f in files:require(sha(root/f)==m["panel_files"][f],"panel checksum mismatch "+f)
    n=m["panel_rows"]
    require((root/"panel.bin").stat().st_size==n*(context+1),"panel byte size mismatch")
    lens=np.load(root/"panel_lengths.npy",allow_pickle=False);docs=np.load(root/"panel_docs.npy",allow_pickle=False)
    require(lens.dtype==docs.dtype==np.int64 and lens.shape==docs.shape==(n,) and (lens>0).all() and (lens<=context).all() and (docs>0).all(),"bad panel masks")
    require(int(lens.sum())==m["counts"]["withheld_targets"] and len(np.unique(docs))==m["counts"]["withheld_docs"],"panel totals mismatch")
    return np.memmap(root/"panel.bin",dtype=np.uint8,mode="r",shape=(n,context+1)),lens,docs

@torch.no_grad()
def score(model,raw,lens,docs,device,batch=4):
    model.eval();t=raw.shape[1]-1;per={}
    for i in range(0,len(raw),batch):
        a=torch.from_numpy(np.asarray(raw[i:i+batch],dtype=np.int64)).to(device)
        mask=torch.arange(t,device=device)[None,:]<torch.from_numpy(lens[i:i+batch]).to(device)[:,None]
        y=a[:,1:].clone().masked_fill(~mask,-100);z=logits(model,a[:,:-1])
        l=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100,reduction="none").reshape_as(y)
        require(torch.isfinite(l).all().item(),"nonfinite panel loss")
        correct=(z.argmax(-1)==y)&mask
        for j,(loss,hit,n) in enumerate(zip(l.sum(-1).tolist(),correct.sum(-1).tolist(),mask.sum(-1).tolist())):
            p=per.setdefault(str(int(docs[i+j])),[0.,0,0]);p[0]+=loss;p[1]+=hit;p[2]+=n
    n=sum(v[2] for v in per.values());require(n==int(lens.sum()),"target count drift")
    return {"targets":n,"bpb":sum(v[0] for v in per.values())/n/math.log(2),"accuracy":sum(v[1] for v in per.values())/n,"per_document":per}

def paired_difference(left,right,seed=20261130,replicates=2000):
    """Document-bootstrap CI conditional on each paired seed; seed spread separately."""
    require(set(left)==set(right) and len(left)>0,"mismatched seed roster")
    seeds=sorted(left);docids=sorted(left[seeds[0]]["per_document"])
    require(len(docids)>0,"empty panel")
    differences=[];loss_diffs=[];counts=None
    for s in seeds:
        a=left[s]["per_document"];b=right[s]["per_document"]
        require(set(a)==set(b)==set(docids),"mismatched documents")
        n=np.array([a[k][2] for k in docids],dtype=np.int64)
        require((n>0).all() and np.array_equal(n,[b[k][2] for k in docids]),"target counts mismatch")
        if counts is None:counts=n
        else:require(np.array_equal(n,counts),"seed target counts mismatch")
        d=np.array([a[k][0]-b[k][0] for k in docids],dtype=np.float64)
        require(np.isfinite(d).all(),"nonfinite loss difference")
        differences.append(float(d.sum()/n.sum()/math.log(2)));loss_diffs.append(d)
    rng=np.random.default_rng(seed);mean_d=np.mean(loss_diffs,axis=0);draw=[]
    for _ in range(replicates):
        idx=rng.integers(0,len(docids),size=len(docids));draw.append(float(mean_d[idx].sum()/counts[idx].sum()/math.log(2)))
    return {"mean_paired_bpb_delta":float(np.mean(differences)),"per_seed_delta":dict(zip(map(str,seeds),differences)),
            "document_bootstrap_95_conditional_on_seeds":[float(x) for x in np.quantile(draw,[.025,.975])],
            "seed_min":min(differences),"seed_max":max(differences),"documents":len(docids),"replicates":replicates}

def aggregate(results):
    groups=collections.defaultdict(dict)
    for v in results:groups[(v["arm"],v["recipe"])][v["seed"]]=v["metrics"]
    out={}
    for (arm,rec),values in groups.items():
        require(len(values)==3,"missing seed")
        out[arm+"_"+rec]={"seed_bpb":{str(s):x["bpb"] for s,x in values.items()},"mean_bpb":float(np.mean([v["bpb"] for v in values.values()]))}
    curriculum={arm:paired_difference(groups[(arm,"staged_ce")],groups[(arm,"shuffled_same_multiset_ce")]) for arm in sorted({k[0] for k in groups})}
    vs_gqa={arm+"_"+rec:paired_difference(values,groups[("A0",rec)]) for (arm,rec),values in groups.items() if arm!="A0"}
    return {"groups":out,"curriculum_staged_minus_shuffled":curriculum,"architecture_minus_gqa_same_recipe":vs_gqa,"interpretation":"Negative BPB delta favors first arm. Bootstrap is conditional on the three trained seeds, not a population-level confidence interval."}

def run(a):
    recipe,pack,receipts=locked_runs(a.recipe,a.pack,a.campaign,a.runs)
    approval=read(a.approval)
    require(approval.get("status")=="APPROVED" and all(isinstance(approval.get(k),str) and approval[k].strip() for k in ("independent_reviewer","split_isolation_evidence","contamination_review_evidence","release_authority")),"missing evaluation approval")
    require(approval.get("campaign_sha256")==sha(a.campaign) and approval.get("panel_manifest_sha256")==sha(a.panel_manifest),"unbound evaluation panel")
    require(approval.get("terminal_receipt_sha256")=={id:v["receipt_sha256"] for id,v in receipts.items()},"terminal receipt roster mismatch")
    # External independent review must verify withheld groups against train/dev.
    panel_manifest=read(a.panel_manifest)
    require(panel_manifest["panel_files"]==pack["panel_files"] and panel_manifest["withheld_inventory_sha256"]==pack["withheld_inventory_sha256"],"reviewed panel identity mismatch")
    raw,lens,docs=panel_open(a.panel,a.panel_manifest,pack["context"])
    torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    results=[]
    for id,v in receipts.items():
        row=v["row"];model=build(row["arm"],row["seed"],pack["context"]).to(a.device)
        require(parameters(model)==v["receipt"]["lock"]["parameter_count"],"parameter mismatch")
        model.load_state_dict(load_file(str(v["path"]/"model.safetensors")))
        result=dict(run_id=id,arm=row["arm"],recipe=row["recipe"],seed=row["seed"],metrics=score(model,raw,lens,docs,a.device))
        results.append(result);write(out/(id+".json"),result)
    write(out/"summary.json",{"status":"ALL_TERMINAL_HELDOUT_LANGUAGE_EVALUATION","approval_sha256":sha(a.approval),"campaign_sha256":sha(a.campaign),"panel_manifest_sha256":sha(a.panel_manifest),"results":aggregate(results),"completed_runs":len(results),"limits":"Language panel only; memory, reasoning, free-generation and inference benchmarks require separately frozen protocols."})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("recipe","pack","campaign","runs","panel","panel-manifest","approval","out"):p.add_argument("--"+k,required=True)
    p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=4)
    run(p.parse_args())
