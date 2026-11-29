"""Search data coverage and trainable router initialization with unchanged inference."""
import hashlib,json,os,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"cog-training-search-014"))
import search as old
from recombine import FAMILIES,NAMES
PREV=Path(os.environ.get("COG014",ROOT.parent/"cog-training-search-014"))
SEEDS=old.SEEDS
TRAIN_NAMES=("Ivo","Leo","Mia","Noa","Pia","Ria","Sam","Tom","Ari","Bea","Cam","Dee","Ian","Kai","Ron","Val")
DEV_NAMES=("Uma","Vic","Wes","Zoe")
TEST_NAMES=("Ema","Fay","Gus","Hal")
TRAIN_WORDS=(("Real","Lies"),("Good","Harm"),("Deem","Joke"),("Oath","Scam"),("Sure","Deny"),("Firm","Gibe"))
DEV_WORDS=("Vows","Ruse");TEST_WORDS=("True","Fake")
assert len(set(TRAIN_NAMES+DEV_NAMES+TEST_NAMES+tuple(NAMES)))==28
assert not set(DEV_WORDS+TEST_WORDS).intersection(x for pair in TRAIN_WORDS+FAMILIES for x in pair)
PANEL=("normal","load","names","words","combined")
# varied names, varied sources, distractor exposure, background-router reset
RECIPES=[(a,b,c,gate) for a,b,c in [(0,0,0),(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,1,1)] for gate in (False,True)]
def render(w,f,names,words,load,rng):
    missing=[i for i in range(4) if i not in w[:2]]
    distract="".join(f"Log: {names[q]}:{d}. " for q,d in zip(missing[:load],rng.integers(4,size=2)))
    out=[]
    for i,(s,y) in enumerate(old.format_episode(w,f)):
        s=s.replace(FAMILIES[f][i//2]+":",words[i//2]+":")
        # Single simultaneous substitution (some training names repeat the base roster).
        import re
        s=re.sub("Ada|Ben|Cia|Dan",lambda m:names[NAMES.index(m.group())],s)
        out.append((s.replace("What code",distract+"What code"),y))
    return out
def setup(seed,gate):
    m=old.build_model("C",seed);p=PREV/"weights"/f"interpolated-{seed}.pt"
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((PREV/"checkpoints.json").read_text())[p.name]
    m.load_state_dict(torch.load(p,weights_only=True))
    if gate:
        # Uniform input-independent initialization toward the native delta path;
        # all four role scores remain trainable on every token.
        with torch.no_grad():
            t=m.parent.local.typ;t.weight.mul_(.05);t.bias.zero_();t.bias[0]=2.
    return m
def fit(m,seed,recipe,steps):
    a,b,c,_=recipe
    rng=np.random.default_rng(seed+15001);prose=np.random.default_rng(815)
    pool,_=old.split(seed);opt=torch.optim.AdamW(m.parameters(),lr=.0004,betas=(.9,.95))
    for step in range(steps):
        m.train();w=pool[rng.integers(len(pool))];f=2*int(rng.integers(2))+w[5]%2
        newname,newword,distr=rng.random(3)
        labels=tuple(rng.choice(TRAIN_NAMES,4,replace=False))
        pair=TRAIN_WORDS[rng.integers(len(TRAIN_WORDS))]
        count=int(rng.integers(1,3))
        names=labels if a and newname<.65 else NAMES
        words=pair if b and newword<.65 else FAMILIES[f]
        load=count if c and distr<.65 else 0
        rows=render(w,f,names,words,load,rng)+render(old.swap(w),f,names,words,load,rng)
        z,y=old.forward(m,rows);loss=F.cross_entropy(z,y)
        z=z.reshape(2,4,-1);ys=y.reshape(2,4);j=torch.arange(2);n,o=ys[:,0],ys[:,2]
        shift=z[j,0,n]-z[j,0,o]-z[j,2,n]+z[j,2,o]
        loss+=.35*F.softplus(2-shift).mean()
        lm=torch.from_numpy(CORP.batch("train",prose,2,64));z=m(lm[:,:-1])
        loss+=.15*F.cross_entropy(z.flatten(0,1),lm[:,1:].flatten())
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
@torch.inference_mode()
def assess(m,seed,audit,full):
    m.eval();_,panels=old.split(seed)
    cases=[(w,f) for w in panels[int(audit)] for f in range(4) if old.parity(w,f)==1]
    if not full:
        choose=np.random.default_rng(8915+seed).choice(len(cases),32,replace=False)
        cases=[cases[i] for i in choose]
    scores={}
    for condition in PANEL:
        rng=np.random.default_rng(3315)
        rows=[render(w,f,(TEST_NAMES if audit else DEV_NAMES) if condition in ("names","combined") else NAMES,
                     (TEST_WORDS if audit else DEV_WORDS) if condition in ("words","combined") else FAMILIES[f],
                     2 if condition in ("load","combined") else 0,rng) for w,f in cases]
        flags=[]
        for i in range(0,len(rows),12):
            z,y=old.forward(m,sum(rows[i:i+12],[]))
            flags.extend((z.argmax(1)==y).reshape(-1,4).all(1).int().tolist())
        scores[condition]=flags
    return scores
def run(job):
    stage,i,seed,steps=job;recipe=RECIPES[i];m=setup(seed,recipe[-1] if steps else False)
    if steps:fit(m,seed,recipe,steps)
    audit=stage=="audit"
    scores=assess(m,seed,audit,audit)
    if stage=="refine":torch.save(m.state_dict(),ROOT/"weights"/f"{i}-{seed}.pt")
    result=dict(recipe=i,seed=seed,steps=steps,scores=scores)
    (ROOT/"results"/f"{stage}-{i}-{seed}.json").write_text(json.dumps(result,separators=(",",":")))
    return result
def rank(rows,i):
    rs=[r for r in rows if r["recipe"]==i]
    values=np.array([[np.mean(r["scores"][k]) for k in PANEL] for r in rs])
    return float(values.mean()+.2*values.mean(1).min())
def batch(jobs):
    with ProcessPoolExecutor(6) as ex:return list(ex.map(run,jobs))
def audit_final(job):
    seed,i=job;m=setup(seed,False)
    if i>=0:m.load_state_dict(torch.load(ROOT/"weights"/f"{i}-{seed}.pt",weights_only=True))
    return assess(m,seed,True,True)
if __name__=="__main__":
    torch.set_num_threads(1);CORP=old.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    a=batch([("screen",i,s,48) for i in range(len(RECIPES)) for s in SEEDS])
    top=sorted(range(len(RECIPES)),key=lambda i:rank(a,i),reverse=True)[:4]
    finalists=sorted(set(top+[0,10,11]))
    b=batch([("refine",i,s,256) for i in finalists for s in SEEDS])
    winner=max(finalists,key=lambda i:rank(b,i))
    (ROOT/"selection.json").write_text(json.dumps(dict(recipes=RECIPES,top=top,finalists=finalists,winner=winner)))
    jobs=[(s,i) for i in sorted(set([-1,0,winner])) for s in SEEDS]
    with ProcessPoolExecutor(6) as ex:results=list(ex.map(audit_final,jobs))
    (ROOT/"audit.json").write_text(json.dumps({f"{s}:{i}":r for (s,i),r in zip(jobs,results)},separators=(",",":")))
