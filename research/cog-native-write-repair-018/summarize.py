import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
groups={}
transfer={}
for p in sorted(ROOT.glob("audit-*.json")):
    tag,seed=p.stem[6:].rsplit("-",1)
    data=json.loads(p.read_text())
    groups.setdefault(tag,{})[seed]={k:(sum(v) if isinstance(v,list) else v) for k,v in data.items()}
for p in sorted(ROOT.glob("transfer-*.json")):
    tag,seed=p.stem[9:].rsplit("-",1)
    data=json.loads(p.read_text())
    transfer.setdefault(tag,{})[seed]={k:{"all_eight":sum(all(r) for r in rows),
                                 "old_four":sum(all(r[:4]) for r in rows),
                                 "new_four":sum(all(r[4:]) for r in rows)}
                                 for k,rows in data['results'].items()}
out=dict(by_seed=groups,transfer=transfer)
for key,vals in groups.items():
    ds=list(vals.values())
    out.setdefault("total",{})[key]={k:sum(d[k] for d in ds)/(len(ds) if k=="dev_bpb" else 1) for k in ds[0]}
for key,vals in transfer.items():
    ds=list(vals.values())
    out.setdefault("all_eight",{})[key]={k:sum(d[k]["all_eight"] for d in ds) for k in ds[0]}
(ROOT/"summary.json").write_text(json.dumps(out,indent=2))
print(json.dumps({k:out.get(k) for k in ("total","all_eight")}))
