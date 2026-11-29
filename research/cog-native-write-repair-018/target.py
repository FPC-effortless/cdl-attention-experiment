"""Verify that the auxiliary loss moved the address geometry it targets."""
from context_floor import *
@torch.inference_mode()
def run(job):
    seed,i=job
    m=build(s.setup,seed,i) if i in (12,13) else s.setup(seed,False)
    if i>=0:m.load_state_dict(torch.load(ROOT/f"{seed}-{i}.pt",weights_only=True))
    m.eval()
    _,(_,ws)=s.old.split(seed)
    cases=[(w,f) for w in ws for f in range(4) if s.old.parity(w,f)==1]
    rng=np.random.default_rng(9918)
    cases=[cases[j] for j in rng.choice(len(cases),64,replace=False)]
    scores=[]
    for i0 in range(0,len(cases),8):
        rows=[]
        for w,f in cases[i0:i0+8]:
            a=s.render(w,f,s.NAMES,s.FAMILIES[f],2,rng)
            rows+=a+bystander_rows(a)
        scores.append(alignment(m,rows).item())
    return np.mean(scores)
if __name__=="__main__":
    torch.set_num_threads(1)
    jobs=[(seed,i) for i in (-1,0,7,8,9,10,11,12,13,14) for seed in s.SEEDS]
    with ProcessPoolExecutor(2) as pool:out=list(pool.map(run,jobs))
    (ROOT/"target.json").write_text(json.dumps({f"{s}:{i}":v for (s,i),v in zip(jobs,out)},indent=2))
