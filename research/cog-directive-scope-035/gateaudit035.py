"""Measure the learned ordinary-write signal for positive, negative and baseline facts."""
from learned035 import *
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);c=Controller();c.load_state_dict(torch.load(HERE/f'controller-{seed}.pt',weights_only=True));c.eval()
    out={}
    for mk in ('Log','Desk','Local file','Daily memo','collision'):
        values=[]
        ds=read(HERE/'confirm.json')
        for src,j in itertools.product((0,1),(0,4)):
            ts=[change(make_rows(w,n,p,src,'match','far')[j][0],p[0] if mk=='collision' else mk) for w,n,p in ds]
            x=s.old.ids(ts);pred=c(x).sigmoid();idx=torch.arange(len(ts))[:,None]
            digit=torch.tensor([[i for i,b in enumerate(t) if b in '0123'] for t in ts])
            rule=torch.tensor([t.index('.') for t in ts])
            values.append(dict(rule=float((pred[torch.arange(len(ts)),rule,0]>.5).float().mean()),p=pred[idx,digit,1].mean(0).tolist(),revision_accepted=j==0))
        out[mk]=values
    store(f'gateaudit-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
