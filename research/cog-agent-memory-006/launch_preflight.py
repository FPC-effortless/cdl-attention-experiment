"""Device engineering checks. No fit, optimizer step or task-accuracy claim."""
import argparse
import json
from pathlib import Path
import time
import torch
from models import build_model, supervised_loss, state_bytes
from observations import FEATURE_DIM, HEAD_SIZES

def run(device):
    torch.set_num_threads(2)
    torch.manual_seed(61202)
    if str(device).startswith('cuda'):
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    results=[]
    for arm in ('cog','gru','mlp'):
        model=build_model(arm,FEATURE_DIM,HEAD_SIZES).to(device)
        x=torch.randn(2,41,FEATURE_DIM,device=device)
        model.eval()
        with torch.no_grad():
            full, state=model(x)
            a, carried=model(x[:,:17])
            b, tail=model(x[:,17:],carried)
            errors={name:float((full[name]-torch.cat([a[name],b[name]],1)).abs().max())
                    for name in full}
        assert max(errors.values())<5e-4,(arm,errors)
        model.train()
        logits,_=model(x)
        targets={name:torch.randint(size,(2,41),device=device) for name,size in HEAD_SIZES.items()}
        loss,_,_,_=supervised_loss(logits,targets)
        loss.backward()
        absent=[name for name,p in model.named_parameters() if p.grad is None]
        nonfinite=[name for name,p in model.named_parameters()
                   if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not absent,(arm,absent)
        assert not nonfinite,(arm,nonfinite)
        results.append(dict(arm=arm,architecture=model.architecture,
                            state_bytes_per_session=state_bytes(state)//2,
                            streaming_max_abs_error=errors,
                            all_parameters_receive_finite_gradients=True,
                            finite_engineering_loss=float(loss.detach())))
    return dict(passed=True,device=str(device),torch_version=torch.__version__,
                observed_unix=time.time(),scientific_training_updates=0,
                optimizer_steps=0,arms=results)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    result=run(args.device)
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
