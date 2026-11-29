from held028 import *
@torch.inference_mode()
def check(job):
    seed,code=job;m=load(seed,code);records,short,long=cases()
    r=np.random.default_rng(28482)
    distant=[(a,''.join(r.choice(list('BCDFGHJKLMNPRSTVWZ')) if j==0 else r.choice(list('abcdefghijklmnopqrstuvwxyz')) for j in range(7))) for a,b in long]
    suffix=[(a,a[:-1]+('x' if a[-1]!='x' else 'z')) for a,b in long]
    out={}
    for label,pairs in [('different',distant),('suffix',suffix)]:
        out[label]=[flag for i in range(0,len(records),4) for flag in evaluate(m,'match','far',records[i:i+4],pairs[i:i+4],True)]
    (ROOT/f'length-{seed}-{code}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:
        for code in ('101','201','c11'):
            while not all((ROOT/f'dev-{s}-{code}.json').exists() for s in SEEDS):time.sleep(2)
            list(ex.map(check,[(s,code) for s in SEEDS]))
