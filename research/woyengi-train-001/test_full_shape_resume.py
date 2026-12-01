"""Full registered-shape engineering continuation; no candidate or real language fit."""
import argparse,json,tempfile,time,platform
from pathlib import Path
import torch
from models import ARMS,build,parameters
from train import train_step,checkpoint,restore,stage_receipt,stage_stop
from corpus import require,sha

def optimizer(model):
    return torch.optim.AdamW([{"params":[p for p in model.parameters() if p.ndim>=2],"weight_decay":.1},{"params":[p for p in model.parameters() if p.ndim<2],"weight_decay":0.}],lr=.0006,betas=(.9,.95),eps=1e-8)

def compare(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return set(a)==set(b) and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return a==b

def run(arm):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    m=build(arm,9001,1024);opt=optimizer(m)
    g=torch.Generator().manual_seed(9901);x=torch.randint(0,256,(16,1025),generator=g);y=torch.randint(0,256,(16,1025),generator=g)
    lock={"device":"cpu","run_id":"ENGINEERING_ONLY_"+arm}
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);r1,t1=train_step(m,opt,x,4,"cpu",0,12800,.0006);p=checkpoint(d,1,m,opt,lock,[r1],t1)
        stage_receipt(d,lock,0,3200,1,16,1024,p,"PAUSED_BEFORE_STAGE_END")
        r2,t2=train_step(m,opt,y,4,"cpu",1,12800,.0006)
        reference={k:v.detach().clone() for k,v in m.state_dict().items()};reference_opt=opt.state_dict();rng=torch.get_rng_state().clone()
        n=build(arm,9001,1024);o=optimizer(n)
        cp=restore(p,n,o,lock,12800);require(cp["curve"]==[r1] and cp["step"]==1,"lost curve/step")
        r3,t3=train_step(n,o,y,4,"cpu",1,12800,.0006)
        require(r2==r3,"step metrics mismatch")
        require(compare(reference,n.state_dict()),"model continuation mismatch")
        require(compare(reference_opt,o.state_dict()),"optimizer continuation mismatch")
        require(torch.equal(rng,torch.get_rng_state()),"RNG mismatch")
        require(not (d/"terminal.json").exists(),"pause promoted to terminal")
        require(stage_stop(0,3200,12800)==3200 and stage_stop(3200,6400,12800)==6400 and stage_stop(9600,None,12800)==12800,"boundary mismatch")
        for bad in (0,3199,12801):
            try:stage_stop(0,bad,12800)
            except ValueError:pass
            else:raise ValueError("invalid boundary admitted")
        return {"status":"FULL_SHAPE_RESUME_ENGINEERING_PASS","arm":arm,"parameters":parameters(m),"context":1024,"global_batch":16,"microbatch":4,"optimizer_state_exact":True,"weights_exact":True,"rng_exact":True,"second_step_loss_exact":True,"pause_receipt_valid":True,"timed_seconds":[t1,t2,t3],"scientific_training_updates":0,"fixture":True}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--out",required=True);a=p.parse_args()
    r=run(a.arm);Path(a.out).write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r),flush=True)
