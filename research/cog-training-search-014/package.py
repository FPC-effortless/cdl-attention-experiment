"""Check artifacts and generate the results table and checkpoint manifest."""
import hashlib,json,zipfile
from pathlib import Path
import numpy as np
from report import ROOT,read,seeds,metrics
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=="__main__":
    r=read("report.json");sel=read("selection.json")
    rec=read("recovery.json");h=read("horizon.json")["horizon"];m=read("interpolation.json");d=read("depth.json")
    paths=list((ROOT/"out").glob("*.json"))
    assert len(paths)==69
    rr=metrics([rec["results"][str(s)] for s in seeds]);ir=metrics(m["audit"])
    plain=read("prose.json");bp={k:float(np.mean([plain[str(s)][k] for s in seeds])) for k in plain[str(seeds[0])]}
    lines=["# Results","",f"Longer comparison uses {h} updates. Each architecture has 960 audit episodes and 60 binding grids pooled across three seeds.","","| Arm and recipe | Revision episodes | Binding grids | Reworded episodes | Sampled BPB | Strict by seed |","|---|---:|---:|---:|---:|---|"]
    def row(k,v):
        assert v["strict"]==sum(v["by_seed"])
        lines.append(f'| {k} | {v["strict"]}/{v["n"]} | {v["binding"]}/{v["grids"]} | {v["reword"]}/{v["n"]} | {v["bpb"]:.3f} | {v["by_seed"]} |')
    for arm,values in r["scores"].items():
        for k in ("parent","matched","selected"):row(arm+" "+k,values[k])
    row("COG recovery curriculum",rr);row("COG interpolation",ir)
    lines+=["","The independent 65,536-byte prose panel uses the same windows for every seed and checkpoint.","",str({k:round(v,4) for k,v in bp.items()}),"","## Stress and rollback","","Counts are strict revision episodes out of 960. The rollback starts with the selected checkpoint and restores only the listed group to its parent value.",""]
    for k,v in r["stress"].items():lines.append(f"- {k}: {v}")
    lines+=["","## Matched depth controls","","Same seed, training examples, recipe and 96 updates. Both start from archived language-and-retrieval parents.",""]
    for k,v in d.items():lines.append(f'- {k} ({v["parameters"]:,} parameters): {v["before"]["strict"]} to {v["after"]["strict"]} of {v["after"]["n"]} revision episodes.')
    rw=read("rewind.json")
    lines+=["","## Stalled seed","",f"COG seed 9731 won {rw['audit'][rw['best']]['strict']}/320 strict audit revisions with the development-selected initialization rewind ({rw['best']}). Its no-rewind control scored {rw['audit']['none']['strict']}/320. All four curriculum recipes and five initialization settings are retained in the evidence archive."]
    (ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    weights=[]
    for seed in seeds:
        weights+=[ROOT/"weights"/f"curve-selected-{seed}-{h}.pt",ROOT/"weights"/f"recover-{seed}-{rec['index']}-{rec['horizon']}.pt",ROOT/"weights"/f"interpolated-{seed}.pt"]
    rewind=read("rewind.json")
    weights.append(ROOT/"weights"/("rewind-"+rewind["best"]+".pt"))
    manifest={p.name:sha(p) for p in weights}
    (ROOT/"checkpoints.json").write_text(json.dumps(manifest,indent=2))
    dest=Path("/mnt/data/COG_014_search_checkpoints.zip")
    if not dest.exists():
        with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED) as z:
            for p in weights:z.write(p,p.name)
            z.write(ROOT/"checkpoints.json","checkpoints.json")
    with zipfile.ZipFile(dest) as z:
        assert all(hashlib.sha256(z.read(n)).hexdigest()==digest for n,digest in manifest.items())
    with zipfile.ZipFile(ROOT/"evidence.zip","w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(paths+list(ROOT.glob("*.json"))):z.write(p,p.relative_to(ROOT))
    for f in ("/mnt/data/COG_014_search_checkpoints.zip",ROOT/"evidence.zip"):
        with zipfile.ZipFile(f) as z:assert z.testzip() is None
