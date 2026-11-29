from owners import *
def flags(rows):return np.asarray(rows,bool).all(1).astype(int)
def read(p):return json.loads(p.read_text())
def samples(pattern,field):
    return [flags(read(ROOT/pattern.format(seed=seed))[field]) for seed in s.SEEDS]
def case_interval(a,b):
    # All model seeds see the same random spelling quartets; resample each shared case jointly.
    v=(np.array(a)-np.array(b)).sum(0);rng=np.random.default_rng(2178)
    return np.quantile(v[rng.integers(len(v),size=(4000,len(v)))].sum(1),[.025,.975]).tolist()
def run():
    selected=read(ROOT/'confirmation-selection.json')['best']
    tags=list(dict.fromkeys(['parent','{}-independent-1','{}-paired-1','{}-rank-1','prime-{}-freeze',selected]))
    out={'best':selected,'confirmation':{},'paired_random_intervals':{}}
    cases={}
    for tag in tags:
        ds=[read(ROOT/f'confirm-{seed}-{tag.format(seed)}.json') for seed in s.SEEDS]
        js=[read(ROOT/f'joint-{tag.format(seed)}'/f'transfer--1-{seed}.json') for seed in s.SEEDS]
        groups={}
        for section,src in [('random',ds),('stress',ds),('results',js)]:
            groups[section]={k:[int(flags(d[section][k]).sum()) for d in src] for k in src[0][section]}
        out['confirmation'][tag]=groups
        cases[tag]=[flags(d['random']['random']) for d in ds]
    for tag in tags:
        out['paired_random_intervals'][tag]={base:case_interval(cases[tag],cases[base]) for base in ('parent','{}-independent-1','{}-paired-1')}
    (ROOT/'summary.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
