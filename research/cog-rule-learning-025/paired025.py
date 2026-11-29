"""Paired world-bootstrap intervals conditional on the three fitted seeds."""
from learn025 import *
def flags(path,condition,metric):
    a=np.asarray(json.loads(path.read_text())[condition],bool)
    return a.all((1,2,3)).astype(int) if metric=='strict' else a[:,:,:,0].all(2).sum(1)
def candidate(seed,arm):
    if arm=='parent':return ROOT/f'test-{seed}-parent.json'
    if arm.startswith('adapt'):return ROOT/f'adapt-{seed}-{arm.split("-")[1]}.json'
    code,mode=arm.split('-')
    return ROOT/f'test-{seed}-long-{seed}-{code}-{mode}-640.json'
def differences():
    out={}
    for first,second in [('000-fresh','000-replay'),('000-fresh','parent'),('110-fresh','000-fresh'),('111-fresh','110-fresh'),('adapt-0.05','adapt-0'),('adapt-0.25','adapt-0')]:
        vals={}
        for c,m in itertools.product(('near_known','near_novel','far_known','far_novel'),('strict','reversals')):
            delta=sum(flags(candidate(s,first),c,m)-flags(candidate(s,second),c,m) for s in SEEDS)
            sampled=delta[np.random.default_rng(25715).integers(len(delta),size=(10000,len(delta)))].sum(1)
            vals[c+'_'+m]=[int(delta.sum()),*np.percentile(sampled,[2.5,97.5]).round().astype(int).tolist()]
        out[first+'_minus_'+second]=vals
    (ROOT/'paired.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':differences()
