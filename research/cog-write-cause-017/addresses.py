"""Protect earlier digit-write addresses only at subsequent distractor digits."""
from factors import *
@torch.inference_mode()
def run(seed):
    m=s.setup(seed,False).eval();_,(_,ws)=s.old.split(seed)
    rows=[(w,f) for w in ws for f in range(4) if s.old.parity(w,f)==1];rng=np.random.default_rng(3315);out=defaultdict(list)
    for i in range(0,len(rows),16):
        group=rows[i:i+16];cells=sum([s.render(w,f,s.NAMES,s.FAMILIES[f],2,rng) for w,f in group],[])
        x=s.old.ids([v for v,y in cells]);cut=cells[0][0].index('What code');beg=cut-24
        _,pre=m(x[:,:beg],carry=True);_,st=m(x[:,:cut],carry=True)
        p=terms(m,x[:,:beg],None);a=terms(m,x[:,beg:cut],pre[1]);previous=(x[:,:beg]>=48)&(x[:,:beg]<=57)
        keys=p['k'][previous].reshape(len(x),3,-1)
        _,sv,v=torch.linalg.svd(keys,full_matrices=False);proj=v.transpose(-1,-2)@((sv>1e-5)[:,:,None]*v)
        digit=(x[:,beg:cut]>=48)&(x[:,beg:cut]<=57)
        for label,M in [('direct',torch.zeros_like(proj)),('old_keys',proj),('rotated',proj.roll((7,7),(1,2)))]:
            B=pre[0][0][1][:,8:]
            for j in range(24):
                k=a['k'][:,j,:,None];h=(k.transpose(1,2)@B).squeeze(1)
                left=k-digit[:,j,None,None]*(M@k)
                B=B+left*((a['g'][:,j]*a['r'][:,j])[:,None]*(a['v'][:,j]-h))[:,None,:]
            out[label].extend(m(x[:,cut:],state=with_bank(st,B))[:,-1].argmax(-1).reshape(-1,4).tolist())
        out['truth'].extend(torch.tensor([y for _,y in cells]).reshape(-1,4).tolist())
        for label,P in [('energy',proj),('rot_energy',proj.roll((7,7),(1,2)))]:
            ks=a['k'][digit].reshape(len(x),2,24);out[label].extend((ks@P*ks).sum(-1).mean(-1).tolist())
    Path(__file__).with_name(f"key-{seed}.json").write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,s.SEEDS))
