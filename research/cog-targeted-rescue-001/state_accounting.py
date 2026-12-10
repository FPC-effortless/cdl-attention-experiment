"""Engineering state accounting, excluding weights and inference temporaries."""
import json,time
from pathlib import Path
import torch
import run as r

def count_state(state):
    tensors=[]
    def visit(v):
        if torch.is_tensor(v):tensors.append(v)
        elif v is not None:
            for a in v:visit(a)
    visit(state);storage={}
    for t in tensors:
        s=t.untyped_storage();storage[(str(t.device),s.data_ptr())]=s.nbytes()
    return {'logical_tensor_bytes':sum(t.numel()*t.element_size() for t in tensors),'unique_backing_storage_bytes':sum(storage.values()),'tensor_count':len(tensors)}

def main():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    result=[];start=time.monotonic()
    with torch.inference_mode():
        for arm in ('U','U_ctx','A0'):
            m,_,receipt=r.load_terminal(Path('inputs'),arm,9001)
            for length in (768,8192):
                x=(torch.arange(length)%256)[None]
                _,state,_=r.ds.prefix(m,x)
                info=count_state(state)
                compact=r.clone(state);z,_,_=r.ds.prefix(m,torch.tensor([[32]]),state);zz,_,_=r.ds.prefix(m,torch.tensor([[32]]),compact)
                err=float((z-zz).abs().max());assert err==0
                result.append({'arm':arm,'seed':9001,'prefix_bytes':length,'batch':1,'dtype':'float32; byte-id carry int64','checkpoint_sha':receipt['sha256'],**info,'cloned_state_storage_bytes':count_state(compact)['unique_backing_storage_bytes'],'clone_continuation_logit_max_error':err})
    Path('results/state_accounting.json').write_text(json.dumps({'scope':'Engineering retained-state measurement only. Excludes weights, allocator reservations, transient peak memory, and autograd training graph. Synthetic bytes; no semantic or speed claim.','wall_seconds':time.monotonic()-start,'rows':result},indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
