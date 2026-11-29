from backbone import *
from time import sleep
@torch.inference_mode()
def check(job):
    seed,ch,a=job;torch.set_num_threads(1);f=P/f'back-{seed}-{ch}-{a}.pt'
    while not f.with_suffix('.json').is_file():sleep(2)
    model=build(seed,ch,a);model.load_state_dict(torch.load(f,weights_only=True));errs=[]
    for w,n,p in read(P/'fresh.json')[:3]:
        for mk in MARKS:
            x=s.old.ids([change(t,mk) for t,y in make_rows(w,n,p,0,'match','far')]);z=model(x);st=None;parts=[]
            for chunk in torch.tensor_split(x,[1,15,39,71],dim=1):
                step,st=model(chunk,state=st,carry=True);parts.append(step)
            errs.append((torch.cat(parts,1)-z).abs().max().item())
    assert max(errs)<.002
    return dict(seed=seed,channels=ch,address=a,chunk_error=max(errs))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        out=list(ex.map(check,[(s,ch,a) for ch,a in itertools.product((128,384),(24,96)) for s in SEEDS]));put('verification.json',out)
