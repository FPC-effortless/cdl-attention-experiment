"""Measure the change each distractor write causes at the eventual native read addresses."""
from factors import *
@torch.inference_mode()
def trace(seed):
    m=s.setup(seed,False).eval();_,(_,ws)=s.old.split(seed)
    rows=[(w,f) for w in ws for f in range(4) if s.old.parity(w,f)==1]
    rng=np.random.default_rng(3315);out=defaultdict(list)
    for i in range(0,len(rows),12):
        cells=sum([s.render(w,f,s.NAMES,s.FAMILIES[f],2,rng) for w,f in rows[i:i+12]],[])
        x=s.old.ids([v for v,y in cells]);cut=cells[0][0].index("What code");beg=cut-24
        _,pre=m(x[:,:beg],carry=True);_,st=m(x[:,:cut],carry=True)
        P=m.parent;l=P.core.blocks[0];h,_,ax=P.local(x[:,cut:],P.core.emb,st[1])
        q=F.normalize(l.readaddr(l.norm(h))[...,8:],dim=-1)
        # Every query address used in layer one's background path during the suffix.
        used=(ax[0].argmax(-1)==0);q=q*used[:,:,None]
        unit,sv,vh=torch.linalg.svd(q,full_matrices=False)
        proj=vh.transpose(1,2)@((sv>1e-5)[:,:,None]*vh)
        a=terms(m,x[:,beg:cut],pre[1]);start=pre[0][0][1][:,8:];t=x[:,beg:cut]
        def clamped(project):
            B=start
            for j in range(24):
                key=a["k"][:,j,:,None]
                actual=(key.transpose(1,2)@B).squeeze(1)
                left=key-project@key
                delta=left*((a['g'][:,j]*a['r'][:,j])[:,None]*(a['v'][:,j]-actual))[:,None,:]
                B=B+delta
            return B
        banks={'native':st[0][0][1][:,8:],'no_writes':start,'protect_query':clamped(proj),'rotated_control':clamped(proj.roll((7,7),dims=(1,2)))}
        # Read-conditioned projection intentionally uses the later question. Diagnostic only.
        for label,B in banks.items():
            out[label].extend(m(x[:,cut:],state=with_bank(st,B))[:,-1].argmax(-1).reshape(-1,4).tolist())
        out['truth'].extend(torch.tensor([y for _,y in cells]).reshape(-1,4).tolist())
        out['projection_rank'].extend((sv>1e-5).sum(-1).tolist())
    Path(__file__).with_name(f"read-{seed}.json").write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(trace,s.SEEDS))
