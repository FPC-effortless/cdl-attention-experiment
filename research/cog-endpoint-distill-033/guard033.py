from boundary033 import *
from reglayer033 import RegisterAwareLayer
import time
class Guard(nn.Module):
    def __init__(self,seed,base,similarity):
        super().__init__();self.m=model(seed);_,ctx,anchor,t=base.split('_')
        l=self.m.parent.core.blocks[0];l.__class__=RegisterAwareLayer
        l.guard_head=Boundary(int(ctx));l.guard_head.load_state_dict(torch.load(ROOT/f'bound-{seed}-{ctx}-{anchor}.pt',weights_only=True))
        l.guard_threshold=float(t);l.guard_similarity=similarity
    def forward(self,x,state=None,carry=False):
        l=self.m.parent.core.blocks[0];l.guard_bytes,hist=features(x,None if state is None else state[1])
        z=self.m(x,state=None if state is None else state[0],carry=carry)
        return (z[0],(z[1],hist)) if carry else z
@torch.inference_mode()
def devguard(job):
    seed,base=job;torch.set_num_threads(1);scores={}
    for t in (.0,.2,.4,.6,.8):
        m=Guard(seed,base,t);scores[str(t)]={k:evaluate(m,dev(),k) for k in ('Log','List','Ink','New tag')}
    dump(f'gdev-{seed}.json',scores)
def trial(job):
    import test033 as e
    seed,tag=job;_,t=tag.split(':');base=json.loads((ROOT/'bchoice.json').read_text())['best']
    e.load=lambda seed,tag:Guard(seed,base,float(t));e.run(job)
if __name__=='__main__':
    while not (ROOT/'bchoice.json').exists():time.sleep(1)
    base=json.loads((ROOT/'bchoice.json').read_text())['best']
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(devguard,[(s,base) for s in SEEDS]))
        ds=[json.loads((ROOT/f'gdev-{s}.json').read_text()) for s in SEEDS]
        b=np.array([json.loads((ROOT/f'devbase-{s}.json').read_text())['Log'] for s in SEEDS]).sum((0,1));r={}
        for t in ds[0]:
            a=np.array([[d[t][k] for k in ('Log','List','Ink','New tag')] for d in ds]).sum((0,2))
            r[t]=[int(a[0,1]>=b[1] and a[0,2]>=b[2]),int(a[1:,1].min()),int(a[:,2].sum()),int(a[0,1])]
        best='guard:'+max(r,key=r.get);dump('gchoice.json',dict(best=best,ranks=r));list(ex.map(trial,[(s,best) for s in SEEDS]))
