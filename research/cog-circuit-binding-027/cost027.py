"""Streaming equivalence, persistent-state cost and held-passage CPU timings."""
from study027 import *
from learn025 import make_rows
from flow026 import s
import time
@torch.inference_mode()
def cost(seed,code):
    m=restore(seed,code)
    rows=[]
    for w,ns in panels()[1][:8]:rows.append(make_rows(w,ns,TEST[0],0,'match','far')[0][0])
    x=s.old.ids(rows);full=m(x)
    _,state=m(x[:,:41],carry=True)
    replay=m(x[:,41:],state=state)
    def bytes_(v):
        if v is None:return 0
        if torch.is_tensor(v):return v.element_size()*v.numel()
        return sum(bytes_(elem) for elem in v)
    timings=[]
    for _ in range(9):
        start=time.process_time();m(x);timings.append(time.process_time()-start)
    return dict(params=sum(v.numel() for v in m.parameters()),state_bytes=bytes_(state)//len(rows),
                max_split_error=(full[:,41:]-replay).abs().max().item(),batch_cpu_ms=float(np.median(timings)*1000))
if __name__=='__main__':
    torch.set_num_threads(1)
    while not (ROOT/'selection.json').exists():time.sleep(2)
    best=json.loads((ROOT/'selection.json').read_text())['best'];out={}
    for c in sorted(set([best,'native','111','011'])):out[c]=cost(SEEDS[0],c)
    assert max(rec['max_split_error'] for rec in out.values())<.002
    (ROOT/'cost.json').write_text(json.dumps(out))
