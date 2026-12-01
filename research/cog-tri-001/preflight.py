import json,torch,math
from model import *

def main():
    torch.set_num_threads(2)
    out=[]
    for scale in SCALES:
        cfg,expected=config(scale);m=build(scale);assert count(m)==expected
        m.eval();x=torch.randint(0,256,(1,12));a=x.clone();a[:,7:]=(a[:,7:]+1)%256
        with torch.no_grad():
            full,state=m(x,carry=True);first,st=m(x[:,:5],carry=True);second,st=m(x[:,5:9],st,True);third,st=m(x[:,9:],st,True)
            err=(torch.cat([first,second,third],1)-full).abs().max().item();causal=(m(a)[:,:7]-full[:,:7]).abs().max().item()
            token=[];st=None
            for xi in x.split(1,1):
                y,st=m(xi,st,True);token.append(y)
            token_err=(torch.cat(token,1)-full).abs().max().item()
            def bs(v):return v.numel()*v.element_size() if torch.is_tensor(v) else sum(bs(q) for q in v) if isinstance(v,(tuple,list)) else 0
            actual_state=bs(state)
        assert max(err,causal,token_err)<2e-4,(scale,err,causal,token_err)
        # Actual full next-byte loss and gradients at every target size. No training claim.
        m.train();loss=F.cross_entropy(m(x[:,:-1]).reshape(-1,256),x[:,1:].reshape(-1));loss.backward()
        finite=all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None);assert finite
        out.append(dict(scale=scale,d=cfg.d,layers=cfg.layers,heads=cfg.heads,ff=cfg.ff,parameters=expected,chunk_max_abs=err,token_max_abs=token_err,causal_max_abs=causal,fp32_state_bytes_12=actual_state,loss=float(loss.detach()),finite_gradients=finite,engineering_only=True))
        print(json.dumps(out[-1]),flush=True);del m
    with open('preflight_results.json','w') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
