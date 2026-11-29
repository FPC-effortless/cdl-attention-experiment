"""Separate written signal size, downstream Jacobian norm and directional alignment."""
from search19 import *
def run(seed):
    m=s.setup(seed,False).eval().requires_grad_(False)
    _,(_,ws)=s.old.split(seed)
    cases=[(w,f) for w in ws for f in range(4) if s.old.parity(w,f)==1]
    out=[]
    for j in range(0,len(cases),12):
        a=[];b=[]
        for n,(w,f) in enumerate(cases[j:j+12]):
            a+=s.render(w,f,s.NAMES,s.FAMILIES[f],2,np.random.default_rng(2900+j+n))
            b+=s.render(s.old.swap(w),f,s.NAMES,s.FAMILIES[f],2,np.random.default_rng(2900+j+n))
        ya=torch.tensor([y for t,y in a]);yb=torch.tensor([y for t,y in b])
        x=s.old.ids([t for t,y in a]);xx=s.old.ids([t for t,y in b])
        cut=a[0][0].index("What code")
        with torch.no_grad():
            _,sa=m(x[:,:cut],carry=True);_,sb=m(xx[:,:cut],carry=True)
        ls=list(sa[0]);h,mat=ls[0];A=mat[:,8:].detach().requires_grad_()
        Delta=sb[0][0][1][:,8:]-A.detach()
        ls[0]=h,torch.cat((mat[:,:8],A),1)
        z=m(x[:,cut:],state=(ls,*sa[1:]))[:,-1]
        idx=torch.arange(len(z));margin=z[idx,yb]-z[idx,ya]
        G=torch.autograd.grad(margin.sum(),A)[0].flatten(1)
        D=Delta.flatten(1)
        measured=torch.stack([D.norm(dim=1),G.norm(dim=1),F.cosine_similarity(G,D,dim=1),(G*D).sum(1)],1)
        out.extend(measured[ya!=yb].detach().tolist())
    (ROOT/f'sensitivity-{seed}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=="__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,s.SEEDS))
