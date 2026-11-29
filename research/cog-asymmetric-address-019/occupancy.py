"""Matched-state occupancy-gating interventions over the entire distractor interval."""
from search19 import *
from collections import defaultdict
@torch.inference_mode()
def run(seed):
    m=s.setup(seed,False).eval();p=m.parent;l=p.core.blocks[0]
    _,(_,ws)=s.old.split(seed)
    cases=[(w,f) for w in ws for f in range(4) if s.old.parity(w,f)==1]
    rng=np.random.default_rng(1901);out=defaultdict(list)
    maxerr=0
    for j in range(0,len(cases),10):
        group=[]
        for w,f in cases[j:j+10]:
            a=s.render(w,f,s.NAMES,s.FAMILIES[f],2,rng);group+=a+r.bystander_rows(a)
        x=s.old.ids([t for t,y in group]);y=torch.tensor([y for t,y in group])
        end=group[0][0].index("What code");start=end-24
        _,pre=m(x[:,:start],carry=True);_,st=m(x[:,:end],carry=True)
        h,_,ax=p.local(x[:,start:end],p.core.emb,pre[1]);u=l.norm(h)
        k=F.normalize(l.address(u)[...,8:],dim=-1);q=F.normalize(l.readaddr(u)[...,8:],dim=-1)
        v=l.payload(u).tanh();g=l.write(u).squeeze(-1).sigmoid().square()*(ax[0].argmax(-1)==0)
        def score(label,B):
            arr=list(st[0]);hh,b=arr[0];arr[0]=(hh,torch.cat([b[:,:8],B],1))
            z=m(x[:,end:],state=(arr,*st[1:]))[:,-1]
            out[label].extend((z.argmax(1)==y).reshape(-1,8).int().tolist())
        score("native",st[0][0][1][:,8:])
        for vector,vec in [('read',q),('write',k)]:
            for alpha in (.5,2):
                original=pre[0][0][1][:,8:]
                banks=[original]*3
                for t in range(end-start):
                    energy=(vec[:,t,None]@banks[0]).squeeze(1).norm(dim=1)
                    gain=(1+alpha*energy).reciprocal()
                    # Equal aggregate effective write gain per position, preserving the gate.
                    mean=(gain*g[:,t]).sum()/g[:,t].sum().clamp_min(1e-12)
                    for i,scale in enumerate((gain,mean,1.)):
                        B=banks[i];old=(k[:,t,None]@B).squeeze(1)
                        banks[i]=B+(scale*g[:,t])[:,None,None]*k[:,t,:,None]*(v[:,t]-old)[:,None,:]
                maxerr=max(maxerr,(banks[2]-st[0][0][1][:,8:]).abs().max().item())
                score(f'{vector}-{alpha}',banks[0]);score(f'{vector}-{alpha}-mean',banks[1])
    assert maxerr<.001
    (ROOT/f'occupancy-{seed}.json').write_text(json.dumps(dict(flags=out,maxerr=maxerr),separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,s.SEEDS))
