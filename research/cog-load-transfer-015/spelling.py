"""Target source-spelling overfit with matched-initial training pairs."""
import os,json
from concurrent.futures import ProcessPoolExecutor
import torch
import sweep as s
import shape_search as shape
import lag_search as ls
PAIRS=(("Fact","Fibs"),("File","Fibs"),("Firm","Fibs"),("Test","Tale"),("Text","Tale"),("Seal","Scam"),("Sure","Scam"),("Record","Rumour"),("Report","Rumour"),("Certain","Corrupt"),("Document","Delusion"),("Exact","Error"),("Signed","Shoddy"),("Logged","Legend"),("Noted","Noise"),("Checked","Chatter"),("Filed","Fraud"),("Witness","Whisper"),("Trusted","Twisted"),("Correct","Crooked"),("Attested","Anecdote"))
assert all(a[0]==b[0] and len(a)==len(b) for a,b in PAIRS)
def build(seed,i):
    m=shape.build(seed,1);m.load_state_dict(torch.load(s.ROOT/"weights"/f"shape-1-{seed}.pt",weights_only=True))
    m.complete_only=bool(i)
    for name,p in m.named_parameters():
        p.requires_grad_(any(name.startswith(k) for k in ("lex_context.","write.","conv.","blend.","shape_table.")))
    return m
def train(job):
    i,seed=job;ls.build=build;ls.CONFIGS=[(64,.0015)]*2;s.TRAIN_WORDS=PAIRS
    return ls.train(("long",seed,i,512),prefix="spell")
def audit(job):
    i,seed=job;m=build(seed,i);m.load_state_dict(torch.load(s.ROOT/"weights"/f"spell-{i}-{seed}.pt",weights_only=True));m.eval()
    with torch.inference_mode():
        x=torch.arange(13,94)[None,:];z=m(x);_,st=m(x[:,:46],carry=True);zz=m(x[:,46:],state=st)
        err=(z[:,46:]-zz).abs().max().item();assert err<.003
    return dict(primary=s.assess(m,seed,True,True),error=err)
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.old.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    jobs=[(i,seed) for i in range(2) for seed in s.SEEDS]
    with ProcessPoolExecutor(4) as ex:a=list(ex.map(train,jobs))
    def metric(i):return sum(sum(r["scores"][k]) for r in a if r["recipe"]==i for k in ("words","combined"))
    best=max((0,1),key=metric)
    with ProcessPoolExecutor(4) as ex:r=list(ex.map(audit,jobs))
    (s.ROOT/"spelling.json").write_text(json.dumps(dict(best=best,results={f"{i}:{seed}":row for (i,seed),row in zip(jobs,r)}),separators=(",",":")))
