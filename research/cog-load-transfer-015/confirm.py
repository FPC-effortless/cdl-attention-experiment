"""Select by full development results and test independent vocabulary challenges."""
import os,json,math,hashlib,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
import sweep as s
import bank_search as b,content_search as c,bootstrap as boot
import shape_search as shape
import lex_search as lex
import conditioned as cond
import lag_search as lag
FAMS=("native","bank","content","boot","lag","cond","lex","shape")
NAMES2=(("Ike","Jan","Kit","Lou"),("Nia","Omi","Paz","Rex"),("Tia","Una","Wyn","Zed"),("Ava","Boz","Coy","Dex"))
WORDS2=(("Valid","False"),("Sound","Bogus"),("Proven","Untrue"),("Genuine","Suspect"),("Honest","Forged"),("Vetted","Fabled"))
def load(fam,seed):
    if fam=="parent":return s.setup(seed,False),s.PREV/"weights"/f"interpolated-{seed}.pt"
    if fam=="native":
        i=json.loads((s.ROOT/"selection.json").read_text())["winner"]
        m=s.setup(seed,False);p=s.ROOT/"weights"/f"{i}-{seed}.pt"
    else:
        i=json.loads((s.ROOT/f"{fam}_audit.json").read_text())["best"]
        m={"bank":b.build,"content":c.model,"boot":lambda seed,i:boot.build(seed),"lag":lag.build,"cond":cond.build,"lex":lex.build,"shape":shape.build}[fam](seed,i)
        p=s.ROOT/"weights"/f"{fam}-{i}-{seed}.pt"
    m.load_state_dict(torch.load(p,weights_only=True));return m,p
def dev(job):
    fam,seed=job;m,_=load(fam,seed)
    return s.assess(m,seed,False,True)
@torch.inference_mode()
def extra(job):
    fam,seed=job;m,p=load(fam,seed);m.eval()
    _,(_,held)=s.old.split(seed);cases=[(w,f) for w in held for f in range(4) if s.old.parity(w,f)==1]
    choice=np.random.default_rng(9415+seed).choice(len(cases),64,replace=False)
    cases=[cases[i] for i in choice]
    conditions=[("clean",None,None,0),("load2",None,None,2),("spaces",None,None,0)]
    conditions += [(f"names{i}",names,None,0) for i,names in enumerate(NAMES2)]
    conditions += [(f"source{i}",None,pair,0) for i,pair in enumerate(WORDS2)]
    conditions += [(f"combined{i}",NAMES2[i%4],pair,2) for i,pair in enumerate(WORDS2)]
    out={}
    for label,names,word,loadn in conditions:
        rng=np.random.default_rng(61615)
        rows=[s.render(w,f,names or s.NAMES,word or s.FAMILIES[f],loadn,rng) for w,f in cases]
        if label=="spaces":rows=[[(x.replace("What code"," "*24+"What code"),y) for x,y in row] for row in rows]
        flags=[];targets=[];standers=[]
        for i in range(0,len(rows),8):
            z,y=s.old.forward(m,sum(rows[i:i+8],[]));ok=(z.argmax(1)==y).reshape(-1,4)
            flags.extend(ok.all(1).int().tolist());targets.extend(ok[:,[0,2]].all(1).int().tolist());standers.extend(ok[:,[1,3]].all(1).int().tolist())
        out[label]=dict(strict=flags,target=sum(targets),bystander=sum(standers))
    rng=np.random.default_rng(915048)
    bp=[]
    for _ in range(32):
        a=torch.from_numpy(s.CORP.batch("dev",rng,4,128));z=m(a[:,:-1]);bp.append(F.cross_entropy(z.flatten(0,1),a[:,1:].flatten()).item()/math.log(2))
    return dict(extra=out,bpb=float(np.mean(bp)),parameters=sum(v.numel() for v in m.parameters()),sha=hashlib.sha256(p.read_bytes()).hexdigest(),file=p.name)
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.old.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    while not all((s.ROOT/f"{k}_audit.json").exists() for k in ("lag","cond","lex","shape")):time.sleep(3)
    jobs=[(f,seed) for f in FAMS for seed in s.SEEDS]
    with ProcessPoolExecutor(4) as ex:rows=list(ex.map(dev,jobs))
    table={f"{f}:{seed}":r for (f,seed),r in zip(jobs,rows)}
    def rank(f):
        x=np.array([[np.mean(table[f"{f}:{seed}"][k]) for k in s.PANEL] for seed in s.SEEDS])
        return x.mean()+.2*x.mean(1).min()
    best=max(FAMS,key=rank)
    (s.ROOT/"decision.json").write_text(json.dumps(dict(best=best,scores={f:rank(f) for f in FAMS},development=table)))
    jobs=[(f,seed) for f in ("parent",best) for seed in s.SEEDS]
    with ProcessPoolExecutor(4) as ex:r=list(ex.map(extra,jobs))
    (s.ROOT/"confirmation.json").write_text(json.dumps(dict(best=best,rows={f"{f}:{seed}":v for (f,seed),v in zip(jobs,r)}),separators=(",",":")))
