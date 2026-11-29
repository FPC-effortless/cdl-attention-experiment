"""Test whether downweighting the native local key hides identity on background writes."""
from repair import *
import repair
from model import Local

class ContextFloor(Local):
    def forward(self,x,emb,last=None):
        if last is None:
            last=x.new_zeros(len(x),4)
        ids=torch.cat((last,x),1)
        a=emb(ids)
        width=x.size(1)
        h=self.trunk(torch.cat([a[:,j:j+width] for j in range(5)],-1))
        k,v,ty=self.key(h),self.val(h),self.typ(h)
        p=ty.softmax(-1)
        mass=p[...,1:].sum(-1,keepdim=True)
        z=self.out(torch.cat([k*(mass+self.floor*(1-mass)),v*p[...,1:2]],-1))
        return a[:,4:]+z,ids[:,-4:].clone(),(ty,self.keyhead(k),self.valhead(v))

def build(base,seed,i):
    m=base(seed,False)
    m.parent.local.__class__=ContextFloor
    m.parent.local.floor={12:.15,13:1.}[i]
    return m

def worker(args):
    stage,seed,i=args
    base=s.setup
    s.setup=lambda seed,gate:build(base,seed,i)
    try:
        if stage=="train":
            while len(CONFIG)<=i:CONFIG.append(None)
            CONFIG[i]=(True,True,True)
            return fit((seed,i,128))
        if stage=="audit":return audit((seed,i))
        import transfer
        return transfer.run((seed,i))
    finally:s.setup=base

if __name__=="__main__":
    torch.set_num_threads(1)
    repair.CORP=s.old.load_corpus("trace_corpus")
    with ProcessPoolExecutor(3) as pool:
        for stage in ("train","audit","transfer"):
            list(pool.map(worker,[(stage,seed,i) for i in (12,13) for seed in s.SEEDS]))
