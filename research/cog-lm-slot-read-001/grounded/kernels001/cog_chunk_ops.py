"""Mathematically equivalent chunk implementations for COG-TRI."""
import torch

def grouped_scan(z,a,s=None):
    if s is None: s=torch.zeros_like(z[:,0])
    b,t,d=z.shape; c=64; n=t//c
    ans=[]
    def prefix(zz,aa):
        A,C=aa,(1-aa)*zz
        j=1
        while j<A.size(-2):
            A,C=(torch.cat((A[...,:j,:],A[...,j:,:]*A[...,:-j,:]),-2),
                 torch.cat((C[...,:j,:],C[...,j:,:]+A[...,j:,:]*C[...,:-j,:]),-2))
            j*=2
        return A,C
    if n:
        A,C=prefix(z[:,:n*c].reshape(b,n,c,d),a[:,:n*c].reshape(b,n,c,d))
        ends=[]
        carry=s
        for ae,ce in zip(A[:,:,-1].unbind(1),C[:,:,-1].unbind(1)):
            ends.append(carry);carry=ae*carry+ce
        ans.append((A*torch.stack(ends,dim=1).unsqueeze(2)+C).reshape(b,n*c,d))
        s=carry
    if t>n*c:
        A,C=prefix(z[:,n*c:],a[:,n*c:])
        y=A*s[:,None]+C;ans.append(y);s=y[:,-1]
    return (ans[0] if len(ans)==1 else torch.cat(ans,1)),s

def affine_delta(k,v,q,g,s,chunk=32):
    """Batched precompute of linear chunk maps; serial carry across chunks."""
    dt=v.dtype
    with torch.autocast(device_type=k.device.type,enabled=False):
        k,v,q,g,s=(x.float() for x in (k,v,q,g,s))
        b,t,d=k.shape;p=v.shape[-1];n=t//chunk
        out=[]
        def folded(K,V,Q,G,state):
            KT=K.transpose(-1,-2)
            L=(G*(K@KT)).tril(-1)
            Z=torch.linalg.solve_triangular(L,G*torch.cat((V,K),dim=-1),upper=False,unitriangular=True)
            A,J=Z.split((p,d),dim=-1)
            W=(Q@KT).tril()
            increment=KT@A
            shrink=KT@J
            constant=W@A
            read=Q-W@J
            incoming=[]
            h=state
            for sh,inc in zip(shrink.unbind(1),increment.unbind(1)):
                incoming.append(h)
                h=h+(inc-sh@h)
            return constant+read@torch.stack(incoming,dim=1),h
        def group(x,c): return x.reshape(b,n,c,-1)
        if n:
            y,s=folded(group(k[:,:n*chunk],chunk),group(v[:,:n*chunk],chunk),
                group(q[:,:n*chunk],chunk),group(g[:,:n*chunk,None],chunk),s)
            out.append(y.reshape(b,n*chunk,p))
        if t>n*chunk:
            a=n*chunk
            y,s=folded(k[:,None,a:],v[:,None,a:],q[:,None,a:],g[:,None,a:,None],s)
            out.append(y[:,0])
        return (out[0] if len(out)==1 else torch.cat(out,1)).to(dt),s
