from analyze import *
data=[json.loads((root/f'acquisition-{seed}.json').read_text()) for seed in (9731,9743,9769)]
a={k:np.array([d[k] for d in data],bool) for k in data[0]}
base=ok['own'][...,2:]
assert np.array_equal(a['normal'],base)
failed=(~fin[...,2:])&(~base)&selected[:,:,None,None,None]
out={}
for mode,v in a.items():
    out[mode]=dict(rescued_of_252=count(failed&v),immediate_correct=count(v),introduced_errors=count(base&~v),recovered_errors=count(~base&v),by_seed_rescued=(failed&v).sum((1,2,3,4)).tolist())
(root/'acquisition-summary.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
