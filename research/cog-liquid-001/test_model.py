import json, time, gc
import torch
from model import *
torch.set_num_threads(2)

def nbytes(x):
    if torch.is_tensor(x):return x.numel()*x.element_size()
    if isinstance(x,(list,tuple)):return sum(nbytes(v) for v in x)
    return 0

def verify(target,arm,train=False):
    c,n=fit(target,SIZES[target],arm);torch.manual_seed(312);m=Model(c);m.eval();ids=torch.randint(c.vocab,(1,13));t0=time.perf_counter()
    with torch.no_grad():
        full,s=m(ids,carry=True);a,ss=m(ids[:,:5],carry=True);b,ss=m(ids[:,5:],ss,carry=True);chunk=torch.cat((a,b),1);err=(full-chunk).abs().max().item();prefix=(full[:,:5]-a).abs().max().item();x=ids.clone();x[:,5:]=(x[:,5:]+1)%c.vocab;y=m(x);causal=(full[:,:5]-y[:,:5]).abs().max().item()
        assert torch.isfinite(full).all() and err<2e-4 and prefix<2e-4 and causal<2e-4,(arm,target,err,prefix,causal)
    rec=dict(target=target,arm=arm,params=n,width=c.d,ff=c.ff,chunk_max_abs=err,prefix_max_abs=prefix,causal_max_abs=causal,state_bytes_13=nbytes(s),elapsed_s=time.perf_counter()-t0)
    if train:
        m.train();opt=torch.optim.AdamW(m.parameters(),lr=3e-4);z=m(ids[:,:-1]);loss=F.cross_entropy(z.reshape(-1,c.vocab),ids[:,1:].reshape(-1));loss.backward();g=[p.grad for p in m.parameters() if p.grad is not None];assert g and all(torch.isfinite(v).all() for v in g);opt.step();rec['gradient_finite']=True;rec['step_loss']=loss.item()
    print(json.dumps(rec),flush=True);return rec

if __name__=='__main__':
    out=[]
    for a in SCHEDULES:
        out.append(verify(1700000,a,True));gc.collect()
    for target in (17000000,170000000):
        out.append(verify(target,'liquid',target==17000000));gc.collect()
    c,_=fit(1700000,96,'liquid');m=Model(c).eval();x=torch.randint(c.vocab,(1,273))
    with torch.no_grad():
        full,s=m(x,carry=True);a,ss=m(x[:,:249],carry=True);b,ss=m(x[:,249:],ss,carry=True);err=(full-torch.cat((a,b),1)).abs().max().item();assert err<2e-4,err
        for k,v in zip(SCHEDULES['liquid'],ss):
            if k=='S':assert v[0].size(2)==255 and v[2]==273
    out.append({'long_carry_tokens':273,'max_abs':err,'state_bytes':nbytes(ss),'local_cache_length':255});print(out[-1]);json.dump(out,open('verification.json','w'),indent=2)
