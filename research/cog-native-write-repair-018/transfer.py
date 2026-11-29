"""Audit all four identities from the same evidence, including unseen spellings."""
from repair import *
FRESH_NAMES=("Jay","Kim","Pam","Roy")
FRESH_PAIRS=(("Proof","Fable"),("Valid","Bogus"))
assert not set(FRESH_NAMES).intersection(s.NAMES+s.TRAIN_NAMES+s.DEV_NAMES+s.TEST_NAMES)
assert not set(sum(FRESH_PAIRS,())).intersection(sum(SOURCE+s.FAMILIES+s.TRAIN_WORDS,())+s.TEST_WORDS+s.DEV_WORDS)
@torch.inference_mode()
def run(job):
    seed,i=job
    m=s.setup(seed,False).eval()
    if i>=0:
        m.load_state_dict(torch.load(ROOT/f"{seed}-{i}.pt",weights_only=True))
    geo={}
    for name_group,ns in [('familiar',s.NAMES),('fresh',FRESH_NAMES)]:
        x=s.old.ids([f"Log: {n}:{d}" for n in ns for d in range(4)])
        p=m.parent
        h,_,ax=p.local(x,p.core.emb)
        l=p.core.blocks[0]
        u=l.norm(h)[:,-1]
        k=F.normalize(l.address(u)[:,8:],dim=-1).reshape(4,4,-1)
        gate=((ax[0][:,-1].argmax(-1)==0)*l.write(u).flatten().sigmoid().square()).mean()
        a,b=torch.where(~torch.eye(4,dtype=torch.bool))
        geo[name_group]=[gate.item(),(k[:,a]*k[:,b]).sum(-1).mean().item(),(k[a]*k[b]).sum(-1).mean().item()]
    _,(_,ws)=s.old.split(seed)
    out={}
    for panel in ("base","new_names","new_sources","both"):
        ns=FRESH_NAMES if panel in ("new_names","both") else s.NAMES
        rows=[]
        rng=np.random.default_rng(29281)
        for w in ws:
            for f in range(4):
                if s.old.parity(w,f)!=1: continue
                ds=rng.choice(4,2,replace=False)
                pair=FRESH_PAIRS[f//2] if panel in ("new_sources","both") else s.FAMILIES[f]
                a=s.render(w,f,ns,pair,2,rng)
                # Force different values for the two additional people in both source conditions.
                def replace_two(text):
                    r=list(FACT.finditer(text))
                    t=list(text)
                    for record,d in zip(r[-2:],ds):t[record.start(2)]=str(d)
                    return "".join(t)
                a=[(replace_two(t),y) for t,y in a]
                rows.append(a+bystander_rows(a))
        flags=[]
        for j in range(0,len(rows),8):
            z,y=s.old.forward(m,sum(rows[j:j+8],[]))
            flags.extend((z.argmax(-1)==y).reshape(-1,8).int().tolist())
        out[panel]=flags
    (ROOT/f"transfer-{i}-{seed}.json").write_text(json.dumps(dict(geometry=geo,results=out),separators=(',',':')))
if __name__=="__main__":
    torch.set_num_threads(1)
    best=json.loads((ROOT/"selection.json").read_text())["best"]
    indices=[int(a) for a in sys.argv[1:]] or sorted(set([-1,0,7,best]))
    with ProcessPoolExecutor(5) as ex:
        list(ex.map(run,[(seed,i) for i in indices for seed in s.SEEDS]))
