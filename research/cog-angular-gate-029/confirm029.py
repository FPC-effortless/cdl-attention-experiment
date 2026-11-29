from run029 import *
from held028 import names,key
from functools import lru_cache
import delayed,time

@lru_cache(None)
def sealed():
    rng=np.random.default_rng(29599);old={key(w) for w,_ in cases()[0]}
    banned={n for _,ns in cases()[0] for n in ns};labels=set()
    for seed in SEEDS:
        for shift,limit in ((0,736),(901,160),(2600,128),(2700,320),(2800,448),(2900,256)):
            banned.update(n for _,ns,*_ in training(seed+shift)[:limit] for n in ns)
        for hard in (0,1):
            tr=np.random.default_rng(seed+29919)
            for _,_,_,u,_,_ in training(seed+2900)[:256]:
                length=int(tr.choice((4,5,6,7)));p=tr.choice(('first','middle','last'))
                labels.update(words(tr,length,p if hard and u<.75 else 'wide'))
    records=[];families={k:[] for k in ('4-wide','7-first','7-middle','7-last','9-first')}
    while len(records)<48:
        v=rng.integers(4,size=4);ids=rng.permutation(4)
        if v[0]==v[1] or len(set(v))==4:continue
        w=ids,v,int(rng.integers(2)),int(rng.choice([a for a in range(4) if a not in v[:2]]))
        if key(w) in old:continue
        old.add(key(w));ns=names(rng)
        while banned.intersection(ns):ns=names(rng)
        records.append((w,ns))
        for k in families:
            n,p=k.split('-');pair=words(rng,int(n),p)
            while set(pair)&labels:pair=words(rng,int(n),p)
            labels.update(pair);families[k].append(pair)
    return records,families

def finalists():
    choice=json.loads((ROOT/'selection.json').read_text())['best']
    codes=sorted(set((choice,'000','010','111')))
    def rank(c):
        a=[np.array(json.loads((ROOT/f'{s}-{c}-256.json').read_text())[k]) for s in SEEDS for k in ('7-first','7-middle')]
        return [int(sum(x.all((1,2,3)).sum() for x in a)),int(sum(x[:,:,:,0].all(2).sum() for x in a))]
    scores={c:rank(c) for c in codes};best=max(scores,key=scores.get)
    (ROOT/'final-choice.json').write_text(json.dumps(dict(best=best,scores=scores)))
    return best

@torch.inference_mode()
def audit(job):
    seed,code=job;module=delayed
    if code in ('prefix','adaptive','combined'):
        import altlayer as module
        from variants029 import advanced
        m=advanced(seed,code);m.load_state_dict(torch.load(ROOT/code/f'{seed}-111-256.pt',weights_only=True))
    else:m=setup(seed,0)
    if code not in ('parent','prefix','adaptive','combined'):m.load_state_dict(torch.load(ROOT/f'{seed}-{code}-256.pt',weights_only=True))
    m.eval();l=m.parent.core.blocks[0];l.capture_gain=True;ws,families=sealed();out={};measures={}
    for case,ps in families.items():
        flags={};trace={}
        for j in range(0,len(ws),4):
            rows=[];r=[];a=[];d=[]
            for n,(w,ns) in enumerate(ws[j:j+4],j):
                for src in (0,1):
                    pair=ps[n]
                    for text,y in make_rows(w,ns,pair,src,'match','far'):
                        rows.append((text,y));r.append(text.index('Rule: ')+6+len(pair[src]));a.append(text.index(pair[src]+':')+len(pair[src]));d.append(text.index(':',a[-1]+1)+1)
            ix=torch.arange(len(rows));x=s.old.ids([t for t,_ in rows]);y=torch.tensor([y for _,y in rows])
            keyvec=F.normalize(l.encoder(m.parent.core.emb(x)),dim=-1);length=len(ps[j][0])
            def endpoint(end):
                start=torch.tensor(end)-length
                return F.normalize(sum(keyvec[ix,start+i].roll(i,-1)*(getattr(l,'prefix_weight',1.) if i==0 else 1.) for i in range(length)),dim=-1)
            exact=(endpoint(r)*endpoint(a)).sum(-1)
            def force(indices):
                def hook(mod,args,z):
                    v=torch.full_like(z,-24);v[ix,indices]=24;return v
                return hook
            for mode in (('normal','timing','gain','address','both') if case=='7-first' else ('normal',)):
                hooks=[];native=module.delta;native_scan=module.scan;signals=[]
                if mode=='timing':
                    hooks=[l.load_key.register_forward_hook(force(r)),l.sample_match.register_forward_hook(force(a))]
                def watch(z,ret,state=None):
                    if z.size(-1)==1:signals.append(z[...,0])
                    return native_scan(z,ret,state)
                def change(k,v,q,g,state):
                    if mode in ('gain','both'):
                        g=g.clone();g[ix,d]=(ix%8<4).to(g)
                    if mode in ('address','both'):
                        k=k.clone();k[ix,d]=q[:,-1].reshape(-1,4,q.size(-1))[:,0].repeat_interleave(4,0)
                    return native(k,v,q,g,state)
                try:
                    module.delta=change;module.scan=watch
                    z=m(x)[:,-1]
                    if mode in ('normal','timing'):
                        rec=torch.stack((exact,signals[0][ix,a],l.logit_trace[ix,d].sigmoid().square()),1)
                        trace.setdefault(mode,[]).extend(rec[::4].reshape(-1,2,3).tolist())
                    flags.setdefault(mode,[]).extend((z.argmax(-1)==y).reshape(-1,2,2,4).int().tolist())
                finally:
                    module.delta=native;module.scan=native_scan
                    for h in hooks:h.remove()
        out[case]=flags;measures[case]=trace
    (ROOT/f'confirm-{seed}-{code}.json').write_text(json.dumps(dict(flags=out,signals=measures,tau=l.conf_scale.exp().item(),mu=l.conf_threshold.tanh().item()),separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(audit,[(s,'parent') for s in SEEDS]))
        while not (ROOT/'selection.json').exists():time.sleep(2)
        codes=set((json.loads((ROOT/'selection.json').read_text())['best'],'000','010','111'))
        while not all((ROOT/f'{s}-{c}-256.json').exists() for s in SEEDS for c in codes):time.sleep(2)
        best=finalists()
        list(ex.map(audit,[(s,c) for c in sorted(set(('000',best))) for s in SEEDS]))
