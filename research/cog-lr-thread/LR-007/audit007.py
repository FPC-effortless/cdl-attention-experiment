import json,itertools,numpy as np
from pathlib import Path
from collections import Counter
P=Path(__file__).parent; R=P.parent/'cog_lr_006'
O=list(itertools.product([-1,0,1],repeat=2)); O.remove((0,0)); PA=list(itertools.combinations(O,2))

def step(x,g,r):
    (a,b),(c,d)=PA[g]; H,W=x.shape[-2:]; i,j=np.indices((H,W)); k=4*x[..., (i-a)%H,(j-b)%W]+2*x+x[..., (i-c)%H,(j-d)%W]; return ((np.asarray(r)[...,None,None]>>k)&1).astype('uint8')
def evolve(x,g,r,d):
    for _ in range(d):x=step(x,g,r)
    return x

def enumerate_hyp(x,y,xd,yd):
    out=[]; r=np.arange(256)
    for g in range(28):
        possible=r.copy()
        for a,b in zip(x,y):
            possible=possible[(step(a,g,possible)==b).all((-1,-2))]
        if not len(possible):continue
        z=np.broadcast_to(xd,(len(possible),*xd.shape)).copy()
        for d in range(1,9):
            z=step(z,g,possible); out.extend((g,int(r),d) for r in possible[(z==yd).all((-1,-2))])
    return sorted(out)

def ans(h,q):return evolve(q,*h)
rows=sum([json.loads((P/f'test_{i}.json').read_text()) for i in [0,256,512,768]],[]);train=sum([json.loads((P/f'train_{i}.json').read_text()) for i in [0,256,512,768]],[]);pred=json.loads((P/'policy_predictions.json').read_text());tset={(r['truth'][0],r['truth'][1]) for r in train};vset={(r['truth'][0],r['truth'][1]) for r in rows};assert not tset&vset;assert not {r['truth'][0] for r in train}&{r['truth'][0] for r in rows};assert not {r['truth'][1] for r in train}&{r['truth'][1] for r in rows}; total=0; htotal=0
for r,v in zip(rows,pred):
    assert r['i']==v['i']; h=[tuple(h) for h in r['h']];true=tuple(r['truth']);q=np.array(r['q']);target=np.array(r['target']);x,y,xd,yd=[np.array(r[k]) for k in ('x','y','xd','yd')]; assert np.array_equal(ans(true,q),target); assert sorted(h)==enumerate_hyp(x,y,xd,yd);htotal+=len(h); qs={k:ans(k,q).tobytes() for k in h};assert (len(set(qs.values()))==1)==r['unique'];
    for m,a in v['methods'].items():
        idx=a['probe']; keep=h
        if idx>=0:
            probe=np.array(r['probes'][idx%8]);truth_obs=evolve(probe,*true[:2],1 if idx<8 else true[2]);keep=[k for k in h if np.array_equal(evolve(probe,*k[:2],1 if idx<8 else k[2]),truth_obs)]
        assert true in keep and len(keep)==a['remaining']; counts=Counter(qs[k] for k in keep);sel=tuple(a['selected']);assert sel in keep and counts[qs[sel]]==max(counts.values());assert (len(counts)==1)==a['unique'];assert (qs[sel]==target.astype('uint8').tobytes())==a['correct'];assert a['false_unique']==(a['unique'] and not a['correct']); total+=1
# Independently compare continuous replay with selected hypothesis
orig=np.load(R/'episodes.npz'); ext=[r for r in json.loads((R/'extension_predictions.json').read_text()) if r['size']==8]; p=np.load(P/'larger_replay_predictions.npz')['pred']; nc=0; correct=[0]*len(p)
for i,r in enumerate(ext):
    s=int(orig['size'][i]);q=orig['q'][i,:s,:s]; ref=ans(r['targeted']['selected'],q);target=orig['target'][i,:s,:s]
    for k,z in enumerate(p):
        assert np.array_equal(z[i,:s,:s],ref);nc+=1;correct[k]+=int(np.array_equal(z[i,:s,:s],target))
audit={'independent_candidate_sets':len(rows),'candidate_hypotheses_checked':htotal,'policy_predictions_checked':total,'continuous_replays_checked':nc,'correct_per_decoder':correct,'train_test_geometry_and_rule_disjoint':True};(P/'audit.json').write_text(json.dumps(audit,indent=2));print(audit)
