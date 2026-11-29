from disjoint import *
def read(f):return json.loads((ROOT/f).read_text())
def countflags(a):
    a=np.asarray(a,bool);return dict(all=int(a.all(1).sum()),updated=int((a[:,0]&a[:,4]).sum()),old_two=int((a[:,:2]&a[:,4:6]).all(1).sum()),later_two=int((a[:,2:4]&a[:,6:8]).all(1).sum()),answers=int(a.sum()))
def main():
    out={'disjoint':{},'historical':{},'strict_ci':{},'baseline':{},'source':{},'joint':{}}
    win=read('confirm-selection.json')['winners']
    for start in win:
        pre=[read(f'base-{seed}-{start}.json') for seed in SEEDS]
        out['baseline'][start]={ns:{k:int(sum(np.asarray(x[ns][k])[:,:2].all(1).sum() for x in pre)) for k in pre[0][ns]} for ns in pre[0]}
        ss=[read(f'source-{seed}-{start}.json') for seed in SEEDS]
        out['source'][start]={ns:{k:np.concatenate([x[ns]['scores'][k] for x in ss]).sum(0).tolist() for k in ss[0][ns]['scores']} for ns in ss[0]}
        control='{}-'+start+'-independent-256';zs='ctx-{}-'+start+'-0';best=win[start]
        tags=sorted({'parent',best,control,zs,'ctx-{}-'+start+'-0.5','ctx-{}-'+start+'-2'})
        flags={}
        for tag in tags:
            name=start+'/'+tag
            ds=[read(f'disjoint-{start}-{tag.format(seed)}-{seed}.json') for seed in SEEDS]
            out['disjoint'][name]={k:countflags(np.concatenate([d[k] for d in ds])) for k in ds[0]}
            flags[tag]={k:np.array([np.asarray(d[k],bool).all(1).astype(int) for d in ds]) for k in ds[0]}
            if tag!='parent':
                hs=[read(tag.format(seed)+'.json')['historical'] for seed in SEEDS]
                out['historical'][name]={k:int(sum(sum(h[k]) for h in hs)) for k in hs[0]}
            joint=[ROOT/f'joint-{seed}-{start}-{tag.format(seed)}'/f'transfer--1-{seed}.json' for seed in SEEDS]
            if all(f.exists() for f in joint):
                js=[json.loads(f.read_text())['results'] for f in joint]
                out['joint'][name]={k:[int(np.asarray(j[k]).all(1).sum()) for j in js] for k in js[0]}
        for tag in tags:
            base=zs if tag.startswith('ctx') else control
            for k in flags[tag]:
                v=(flags[tag][k]-flags[base][k]).sum(0);rng=np.random.default_rng(2217)
                ci=np.quantile(v[rng.integers(len(v),size=(5000,len(v)))].sum(1),[.025,.975])
                out['strict_ci'][start+'/'+tag+'/'+k]=[int(v.sum()),*ci.tolist()]
    (ROOT/'summary.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
