from disjoint import *
def main():
    seen=set();trained_names=set(BLOCK)
    for seed in SEEDS:
        rng=np.random.default_rng(22807+seed)
        for step in range(320):
            seen.add(key(worlds(1,rng)[0]))
            if rng.random()<.4:trained_names.update(names(rng))
            rng.integers(len(s.FAMILIES))
    ws,rosters=panel();keep=np.array([key(w) not in seen and not set(ns)&trained_names for w,ns in zip(ws,rosters)])
    out={'worlds_per_seed':int(keep.sum()),'arms':{}}
    for alpha,aux in itertools.product((0,2),(0,1)):
        ds=[json.loads((ROOT/f'gate-{seed}-{alpha}-{aux}.json').read_text()) for seed in SEEDS]
        d={'historic':{k:int(sum(sum(x['historical'][k]) for x in ds)) for k in ds[0]['historical']}}
        for label in ('known','fresh'):
            a=np.array([np.array(x[label]['flags'])[keep] for x in ds],bool);d[label]={'strict':[int(v.all(1).sum()) for v in a],'mean_gate':[x[label]['mean_gate'] for x in ds]}
        out['arms'][f'{alpha}:{aux}']=d
    (ROOT/'gate-summary.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
