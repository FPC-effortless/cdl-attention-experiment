from exp034 import *
import reglayer033 as reg
@torch.inference_mode()
def audit(seed):
    torch.set_num_threads(1);m=base(seed);l=m.m.parent.core.blocks[0];result={}
    for mark in ('Desk','Local file','Log'):
        batches=[]
        for w,n,p in panel():
            for src in (0,1):
                for j,(t,y) in enumerate(make_rows(w,n,p,src,'match','far')):
                    rev=t.index(p[src]+':')
                    batches.append((t,y,p[src],j%8<4))
        res={}
        for mode in ('original','early','late','first_edge','last_edge','sample_revision','clamp_late','clamp_early','clamp_revision'):
            flags=[];gs=[]
            for off in range(0,len(batches),64):
                rows=batches[off:off+64];texts=[];indices=[];edges=[];revision=[]
                for t,y,p,accepted in rows:
                    hits=list(re.finditer('Log:',t));parts=[]
                    for z,match in enumerate(hits):
                        parts.append(mark if (mode not in ('early','late') or ((z<2)==(mode=='early'))) else 'Log')
                    it=iter(parts);t=re.sub('Log:',lambda _:next(it)+':',t);texts.append(t)
                    r=t.index(p+':');revision.append(r+len(p))
                    spans=list(re.finditer(r'[A-Za-z]+:[0-3]',t));idx=[h.end()-1 for h in spans];assert len(idx)==5
                    indices.append(idx);ed=[]
                    for a in list(re.finditer(re.escape(mark)+':',t))[:2]:
                        e=[i for i in range(a.start()+1,a.end()) if t[i-1].isalpha() and not t[i].isalpha()]
                        ed.append(e[0] if mode=='first_edge' else e[-1])
                    edges.append(ed)
                hooks=[];native=reg.delta
                def block(mod,args,z):
                    z=z.clone()
                    for j,e in enumerate(edges):z[j,e]=-24
                    return z
                if mode in ('first_edge','last_edge'):hooks=[l.load_key.register_forward_hook(block),l.sample_match.register_forward_hook(block)]
                if mode=='sample_revision':
                    def sample(mod,args,z):
                        z=torch.full_like(z,-24);z[torch.arange(len(z)),revision]=24;return z
                    hooks.append(l.sample_match.register_forward_hook(sample))
                def gain(k,v,q,g,b):
                    ix=torch.arange(len(rows));d=torch.tensor(indices);gs.extend(g[ix[:,None],d].tolist());g=g.clone()
                    if mode=='clamp_late':g[ix[:,None],d[:,3:]]=1
                    if mode=='clamp_early':g[ix[:,None],d[:,:2]]=1
                    if mode=='clamp_revision':g[ix,d[:,2]]=g.new_tensor([int(r[3]) for r in rows])
                    return native(k,v,q,g,b)
                try:
                    reg.delta=gain
                    pred=m(s.old.ids(texts))[:,-1].argmax(-1);flags.extend((pred==torch.tensor([r[1] for r in rows])).tolist())
                finally:
                    reg.delta=native
                    for h in hooks:h.remove()
            a=np.array(flags).reshape(-1,2,2,4);res[mode]=dict(counts=[int(a[...,0].all(2).sum()),int(a.all((1,2,3)).sum())],gain=np.array(gs).reshape(-1,2,2,4,5).mean((0,1,3)).tolist(),correct=a.sum((0,1)).tolist())
        result[mark]=res
    dump(f'mechanism-{seed}.json',result)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(audit,SEEDS))
