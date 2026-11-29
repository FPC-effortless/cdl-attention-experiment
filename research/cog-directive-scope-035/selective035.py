"""Development-selected selective correction with the same learned weights."""
from learned035 import *
ARMS2=list(itertools.product((.35,.55,.75,.9),(.03,.12,.4)))
class Selective(Learned):
    def __call__(self,x):
        load,ordinary=self.controller(x).sigmoid().unbind(-1);self.layer.scope_mask=load>.5
        native=postlayer.delta;prob,limit=self.operating
        def correct(k,v,q,g,b):
            floor=self.raw.sigmoid().square()*(g>0)
            return native(k,v,q,torch.where((ordinary>=prob)&(g<limit),torch.maximum(g,floor),g),b)
        try:postlayer.delta=correct;return self.m(x)
        finally:postlayer.delta=native

@torch.inference_mode()
def run(job):
    stage,seed=job;torch.set_num_threads(1);c=Controller();c.load_state_dict(torch.load(HERE/f'controller-{seed}.pt',weights_only=True));model=Selective(seed,c.eval())
    if stage=='dev':
        ds=read(HERE/'screen.json');spec=[(m,'ordinary',ds) for m in MARKS[:4]]
        arms=ARMS2
    else:
        ds=read(HERE/'confirm.json');spec=[(m,'ordinary',ds) for m in MARKS]+[('Log','FreshC',third())]
        arms=[tuple(read(HERE/'select-choice.json')['best'])]
    out={}
    for mk,st,worlds in spec:
        batch=list(jobs(worlds,mk,st));v={}
        for arm in arms:
            model.operating=arm;v[str(arm)]=measure(model,batch,len(worlds))
        out[mk+'|'+st]=v;store(f'select-{stage}-{seed}.json',out)
def choose():
    ds=[read(HERE/f'select-dev-{s}.json') for s in SEEDS];parents=[read(HERE/f'screen-{s}.json') for s in SEEDS]
    ref=np.array([d['Log|ordinary']['none/native'] for d in parents]).sum((0,1));scores={}
    for arm in ARMS2:
        a=np.array([[d[k][str(arm)] for d in ds] for k in ds[0]]).sum((1,2))
        scores[arm]=[int(a[0,1]>=ref[1] and a[0,2]>=ref[2]),int(a[1:,2].min()),int(a[1:,1].min()),int(a[:,2].sum()),int(a[:,1].sum())]
    store('select-choice.json',dict(best=list(max(scores,key=scores.get)),scores={str(k):v for k,v in scores.items()}))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(run,[('dev',s) for s in SEEDS]));choose()
        list(ex.map(run,[('test',s) for s in SEEDS]))
