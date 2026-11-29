"""Check the intervention identity at zero, streaming equivalence, and write context."""
from context_floor import *
@torch.inference_mode()
def main():
    out={}
    for seed in s.SEEDS:
        m=s.setup(seed,False).eval()
        p=m.parent
        x=s.old.ids([f"Log: {n}:{v}" for n in s.NAMES for v in range(4)])
        h,_,ax=p.local(x,p.core.emb)
        mass=ax[0][:,-1].softmax(-1)[:,1:].sum(-1).mean().item()
        y=m(x)
        p.local.__class__=ContextFloor
        p.local.floor=0.
        identical=(m(x)-y).abs().max().item()
        assert identical==0
        errs=[]
        for floor in (.15,1.):
            p.local.floor=floor
            z=m(x)
            _,state=m(x[:,:5],carry=True)
            tail=m(x[:,5:],state=state)
            errs.append((tail-z[:,5:]).abs().max().item())
        assert max(errs)<.003
        out[seed]=dict(params=sum(v.numel() for v in m.parameters()),key_mass=mass,identity_error=identical,stream_error=errs)
    (ROOT/"verify.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":
    torch.set_num_threads(1);main()
