"""Produce auditable summaries and package the final, standalone inference weights."""
import hashlib,json,shutil,sys,zipfile,time
from pathlib import Path
import numpy as np
import torch
import sweep as s
import confirm as c
from load_checkpoint import load_checkpoint
R=s.ROOT
def rd(f):return json.loads((R/f).read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def counts(rows):
    return {k:sum(sum(r[k]) for r in rows) for k in s.PANEL}
def truth(x):return np.concatenate([np.asarray(row,dtype=bool) for row in x])
def audit(f):
    if f in ("parent","native","basic"):
        i={"parent":-1,"native":rd("selection.json")["winner"],"basic":0}[f]
        d=rd("audit.json");return [d[f"{seed}:{i}"] for seed in s.SEEDS]
    return [rd(f+"_audit.json")["results"][str(seed)]["enabled"] for seed in s.SEEDS]
def main():
    while not all((R/f).exists() for f in ("gate_calibration.json","source_response.json","name_repeat.json","fresh_names.json","specialist.json","spelling.json","letters.json","blind_sources.json","completed_sources.json")):time.sleep(3)
    torch.set_num_threads(1);decision=rd("decision.json");best=decision["best"];confirm=rd("confirmation.json")
    initial=audit("parent");winner=audit(best);results={f:counts(audit(f)) for f in ("parent","basic",*c.FAMS)}
    for f in ("lex","shape"):
        results[f+"_permuted"]=counts([rd(f+"_audit.json")["permuted"][str(seed)]["enabled"] for seed in s.SEEDS])
    for arm in ("GQA","GRU"):
        for label in ("parent","adapted"):
            results[arm+"_"+label]=counts([rd(f"results/baseline-{arm}-{seed}.json")[label] for seed in s.SEEDS])
    cal=rd("gate_calibration.json");results["optional_gate_operating_point"]=counts(cal["audit"])
    sp=rd("spelling.json")
    for i in (0,1):results[f"balanced_initials_{i}"]=counts([sp["results"][f"{i}:{seed}"]["primary"] for seed in s.SEEDS])
    paired={}
    for k in s.PANEL:
        a=truth([r[k] for r in winner]);b=truth([r[k] for r in initial])
        assert len(a)==len(b)==960
        paired[k]=dict(gained=int((a&~b).sum()),lost=int((b&~a).sum()))
    broad={}
    for f in ("parent",best):
        rows=[confirm["rows"][f"{f}:{seed}"] for seed in s.SEEDS]
        broad[f]={k:sum(sum(r["extra"][k]["strict"]) for r in rows) for k in rows[0]["extra"]}
        broad[f]["prose_bpb"]=float(np.mean([r["bpb"] for r in rows]))
    repeat={k:{p:sum(v) for p,v in d.items()} for k,d in rd("repeat.json").items()}
    names_repeat={k:{p:sum(flags) for p,flags in v.items()} for k,v in rd("name_repeat.json").items()}
    repeat["9731"]=counts([rd("cond_audit.json")["results"]["9731"]["enabled"]])
    nfiles=list((R/"results").glob("*.json"))
    # Six architecture-comparator entries each contain a reconstructed 014 fit and a new adaptation fit.
    nfit=len(nfiles)+len(list((R/"results").glob("baseline*.json")))
    result=dict(winner=best,trained_executions=nfit,panels=results,paired=paired,per_seed=[counts([v]) for v in winner],transfer=broad,controlled_branch_initializations=repeat,spelling_continuation=names_repeat,serving=rd("serving.json"))
    (R/"summary.json").write_text(json.dumps(result,indent=2))
    lines=["# Experiment 015 results","",f"Development-selected family: {best}. All primary rows have 960 episodes per column. Three seeds use 320 episodes each. A strict episode has four correct next-token answers.","",
           "| Family | Clean | Two other records | New names | New source words | All changes |","|---|---:|---:|---:|---:|---:|"]
    for f,v in results.items():lines.append("| "+f+" | "+" | ".join(str(v[k]) for k in s.PANEL)+" |")
    lines+=["","## Additional vocabulary challenge","","Each roster or source pair is tested on 192 episode evaluations pooled over three seeds; the same facts are reused across lexical variants.","",
            "| Change | Parent | Selected |","|---|---:|---:|"]
    for k in broad[best]:
        if k!='prose_bpb':lines.append(f"| {k} | {broad['parent'][k]} | {broad[best][k]} |")
    lines+=["","Controlled branch initialization replicates and per-seed scores are in summary.json. Corresponding numeric labels for name rosters and source families are defined in confirm.py."]
    blind=rd("blind_sources.json");complete=rd("completed_sources.json")
    lines+=["","## Later source repair on six reserved pairs","","Each pair has 192 strict episode evaluations per column. The follow-up was selected on development. These six pairs were reserved before its audit was examined.","","| New pair | Parent | Main finalist | Source follow-up | Source follow-up with two distractors and new names | Completed-word run |","|---|---:|---:|---:|---:|---:|"]
    for j,pair in enumerate(blind["new"]):
        def total(k,load):return sum(sum(blind["rows"][f"{seed}:{k}"][f"{j}:{load}"]) for seed in s.SEEDS)
        lines.append("| "+"/".join(pair)+" | "+" | ".join(map(str,(total("parent",0),total(best,0),total("followup",0),total("followup",1),sum(sum(r[f"{j}:0"]) for r in complete.values()))))+" |")
    lines+=["","## Spelling diversity at fixed initialization","","All continuations have 384 additional updates. Baseline and random-name runs share the fact and source sequence.","","| Native seed | Branch initialization | Original roster, new-name successes /320 | Generated identifiers, new-name successes /320 | Additional four rosters, original /256 | Additional four rosters, generated /256 |","|---|---|---:|---:|---:|---:|"]
    extra_names=rd("fresh_names.json")
    for original,initial in ((9731,9731),(9731,13115),(9731,34115),(9743,9743),(9769,9769)):
        n=[f"{original}:{initial}:{w}" for w in (0,1)]
        values=[original,initial,*[names_repeat[k]["names"] for k in n],*[sum(map(sum,extra_names[k])) for k in n]]
        lines.append("| "+" | ".join(map(str,values))+" |")
    (R/"RESULTS.md").write_text("\n".join(lines)+"\n")
    tmp=R/"selected";tmp.mkdir(exist_ok=True);manifest=dict(family=best,weights={},optional_global_write_setting=cal["grid"][cal["best"]])
    for seed in s.SEEDS:
        info=confirm["rows"][f"{best}:{seed}"];p=R/"weights"/info["file"]
        assert info["sha"]==digest(p)
        dest=tmp/f"COG015-{seed}.pt";shutil.copyfile(p,dest)
        manifest["weights"][str(seed)]={"filename":dest.name,"sha256":info["sha"]}
    (tmp/"manifest.json").write_text(json.dumps(manifest,indent=2))
    for seed in s.SEEDS:
        restored=load_checkpoint(tmp,seed);native,_=c.load(best,seed)
        w=s.old.split(seed)[1][1][0];x=s.old.ids([row[0] for row in s.render(w,1,s.NAMES,s.FAMILIES[1],2,np.random.default_rng(12))])
        with torch.inference_mode():assert torch.equal(restored(x),native.eval()(x))
    # Store the name-diversity follow-up and the highest development source-score
    # variant without duplicating identical backbone tensors.
    def add_variant(folder,family,paths,shared_variant=None,**settings):
        dest=tmp/folder;dest.mkdir(exist_ok=True);meta=dict(family=family,weights={},**settings)
        for seed,p in zip(s.SEEDS,paths):
            if shared_variant:
                br=tmp/shared_variant;baseinfo=json.loads((br/"manifest.json").read_text())["weights"][str(seed)]
                base=load_checkpoint(br,seed).state_dict()
            else:
                baseinfo=manifest["weights"][str(seed)]
                base=torch.load(tmp/baseinfo["filename"],weights_only=True)
            st=torch.load(p,weights_only=True)
            shared=[k for k,v in st.items() if k in base and torch.equal(base[k],v)]
            changed={k:v for k,v in st.items() if k not in set(shared)}
            out=dest/f"COG015-{seed}.pt";torch.save(changed,out)
            meta["weights"][str(seed)]=dict(filename=out.name,sha256=digest(out),base_filename=baseinfo["filename"],base_sha256=baseinfo["sha256"],shared=shared)
            if shared_variant:meta["weights"][str(seed)]["shared_variant"]=shared_variant
        (dest/"manifest.json").write_text(json.dumps(meta,indent=2))
        for seed,p in zip(s.SEEDS,paths):
            st=torch.load(p,weights_only=True);loaded=load_checkpoint(dest,seed).state_dict()
            assert set(loaded)==set(st) and all(torch.equal(loaded[k],v) for k,v in st.items())
    ci=rd("cond_audit.json")["best"]
    add_variant("diverse-names","cond",[R/"weights"/f"names1_{seed}-{ci}-{seed}.pt" for seed in s.SEEDS])
    d=decision["development"]
    def source_score(f):return sum(sum(d[f"{f}:{seed}"][k]) for seed in s.SEEDS for k in ("words","combined"))
    specialist=max(c.FAMS,key=source_score)
    if specialist!=best and source_score(specialist)>source_score(best):
        add_variant("source-specialist",specialist,[c.load(specialist,seed)[1] for seed in s.SEEDS])
    si=sp["best"]
    shared="source-specialist" if specialist=="shape" and (tmp/"source-specialist").exists() else None
    add_variant("source-followup","spelling",[R/"weights"/f"spell-{si}-{seed}.pt" for seed in s.SEEDS],shared_variant=shared,complete_only=bool(si))
    if si!=1:add_variant("completed-words","spelling",[R/"weights"/f"spell-1-{seed}.pt" for seed in s.SEEDS],shared_variant="source-followup",complete_only=True)
    with zipfile.ZipFile("/mnt/data/COG_015_selected_checkpoints.zip","w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(tmp.rglob("*")):
            if p.is_file():z.write(p,p.relative_to(tmp))
    with zipfile.ZipFile(R/"evidence.zip","w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(nfiles+list(R.glob("*.json"))+[tmp/"manifest.json"]):z.write(p,p.relative_to(R))
    for p in (R/"evidence.zip","/mnt/data/COG_015_selected_checkpoints.zip"):
        with zipfile.ZipFile(p) as z:assert z.testzip() is None
if __name__=="__main__":main()
