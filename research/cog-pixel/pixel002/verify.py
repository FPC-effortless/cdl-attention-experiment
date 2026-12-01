"""Engineering preflight only. Random inputs, no fit."""
import hashlib,json,platform,time
from pathlib import Path
import torch
from torch.nn import functional as F
from pixel_model import ARMS,match_parameters,caption_ids
def main():
    torch.set_num_threads(2); torch.manual_seed(20261130); raw=Path(__file__).with_name('repair009.py').read_bytes(); blob=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest(); assert blob=='31c3555521469425d884c700aed01b48c4fab50e',blob
    records=[]
    for arm in ARMS:
        for traversal in ('raster','snake'):
            m,ff,n=match_parameters(arm,traversal=traversal); assert abs(n-1700000)<300,(arm,n)
            c=torch.tensor([caption_ids('a red sword'),caption_ids('blue potion')]); x=torch.randint(0,4096,(2,256)); x[:,0]=4096; m.eval(); t=time.perf_counter()
            with torch.no_grad():
                z=m(x,c); x2=x.clone(); x2[:,129:]=(x2[:,129:]+177)%4096; leak=(z[:,:129]-m(x2,c)[:,:129]).abs().max().item(); s=None; chunks=[]; cond=m.encode_caption(c)
                for a,b in [(0,13),(13,81),(81,149),(149,256)]:
                    zz,s=m(x[:,a:b],cond=cond,state=s,carry=True); chunks.append(zz)
                err=(z-torch.cat(chunks,1)).abs().max().item(); s=None; step=[]
                for i in range(12):
                    zz,s=m(x[:,i:i+1],cond=cond,state=s,carry=True); step.append(zz)
                step_err=(z[:,:12]-torch.cat(step,1)).abs().max().item(); caption_delta=(z-m(x,c.flip(0))).abs().mean().item()
            assert leak<1e-5 and err<2e-4 and step_err<2e-4 and caption_delta>0,(arm,leak,err,step_err,caption_delta)
            m.train(); zz=m(x[:,:32],c); loss=F.cross_entropy(zz.reshape(-1,4096),torch.randint(0,4096,(2*32,)));loss.backward(); grads=[p.grad for p in m.parameters() if p.grad is not None]; assert all(torch.isfinite(g).all() for g in grads) and torch.isfinite(loss)
            row={'arm':arm,'traversal':traversal,'parameters':n,'ff':ff,'causal_max_error':leak,'chunk_max_error':err,'step_max_error':step_err,'caption_logit_delta':caption_delta,'finite_backward':True,'gradient_connected_parameters':sum(p.numel() for p in m.parameters() if p.grad is not None),'seconds':time.perf_counter()-t}; records.append(row); print(json.dumps(row),flush=True)
    out={'status':'PASS','source_git_blob':blob,'source_sha256':hashlib.sha256(raw).hexdigest(),'torch':torch.__version__,'device':'CPU','python':platform.python_version(),'scope':'random input engineering preflight; no training or image quality claims','records':records}; Path(__file__).with_name('preflight.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
