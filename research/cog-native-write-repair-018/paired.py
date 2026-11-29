"""Paired bootstrap of held base grids conditional on these three model seeds."""
from repair import *
def run():
    out={}
    for i in (0,7,8,12,13,14):
        panel={}
        for kind in ("normal","load","names","words","bystanders","eight"):
            groups=[]
            for seed in s.SEEDS:
                def values(j):
                    if kind=="eight":
                        e=json.loads((ROOT/f"transfer-{j}-{seed}.json").read_text())
                        return np.array([all(x) for x in e["results"]["base"]],int)
                    return np.array(json.loads((ROOT/f"audit-{j}-{seed}.json").read_text())[kind])
                delta=values(i)-values(-1)
                _,(_,ws)=s.old.split(seed)
                labels=[s.old.key(w) for w in ws for f in range(4) if s.old.parity(w,f)==1]
                assert len(labels)==len(delta)==320
                groups.append(np.array([delta[[x==key for x in labels]].sum() for key in sorted(set(labels))]))
            rng=np.random.default_rng(1818)
            draws=sum(v[rng.integers(len(v),size=(4000,len(v)))].sum(1) for v in groups)
            panel[kind]=dict(difference=[int(v.sum()) for v in groups],grid_bootstrap95=np.quantile(draws,[.025,.975]).tolist())
        out[i]=panel
    (ROOT/"paired.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":run()
