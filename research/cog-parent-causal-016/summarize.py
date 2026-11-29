from pathlib import Path
import json
import numpy as np
p=Path(__file__).resolve().parent
d=json.loads((p/"raw.json").read_text());out={}
for panel in next(iter(d.values())):
    a={k:np.concatenate([v[panel][k] for v in d.values()]) for k in next(iter(d.values()))[panel]}
    truth=a.pop("truth")
    ok={k:(v==truth).all(1) for k,v in a.items()}
    eligible=ok["full"]&~ok["self"]
    different=(a["full"]!=a["self"]).any(1)
    out[panel]=dict(n=len(truth),eligible=int(eligible.sum()),changed=int(different.sum()),components={k:dict(strict=int(ok[k].sum()),rescued=int((ok[k]&eligible).sum()),lost=int((ok["self"]&~ok[k]).sum()),matches_changed_donor=int(((a[k]==a["full"]).all(1)&different).sum())) for k in ok})
(p/"summary.json").write_text(json.dumps(out,indent=2))
