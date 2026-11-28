"""Fixed-pool symbolic calibration: does the loss work with repeated exposure?"""
from pathlib import Path
import json
import sys
from run import F, blocks, batches, build_model, evaluate_seen, grids, ids, reversal, torch


def fit(seed,weight):
    torch.set_num_threads(1)
    model=build_model("C",seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.0008,betas=(.9,.95),weight_decay=.01)
    block=next(blocks(seed,"symbol",True))
    trace=[]
    for epoch in range(64):
        model.train()
        for batch in batches(block,True):
            x=ids([t for t,_ in batch]);y=torch.tensor([v for _,v in batch])
            opt.zero_grad()
            z=model(x)[:,-1];loss=F.cross_entropy(z,y)
            if weight:loss=loss+weight*reversal(z,y)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        if epoch+1 in (1,4,16,32,64):
            model.eval()
            trace.append(dict(steps=(epoch+1)*4,seen=evaluate_seen(model,block),held=grids(model,"symbol")))
    return dict(seed=seed,weight=weight,trajectory=trace)


if __name__=="__main__":
    Path(sys.argv[3]).write_text(json.dumps(fit(int(sys.argv[1]),int(sys.argv[2])),indent=2))
