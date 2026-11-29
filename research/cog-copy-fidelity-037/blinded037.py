"""Single independent measurement with paired before/after records for all selected fits."""
from scale037 import *
import time
@torch.inference_mode()
def job(task):
    seed,tag,k,p=task;torch.set_num_threads(1);x,y,q=data.build(3000,379115);xx,yy=data.swap(x,y,q)
    if tag=='gqa':
        m,_=build(96,'GQA',seed);ck=torch.load(root/f'g{seed}'/'checkpoint.pt',weights_only=True);m.load_state_dict(ck['weights'])
    else:
        m,_=model(seed,k,p)
        if tag!='parent':
            f=P/(tag+'.pt')
            while not f.exists():time.sleep(2)
            for attempt in range(8):
                try:m.load_state_dict(torch.load(f,weights_only=True));break
                except (RuntimeError,EOFError):
                    if attempt==7:raise
                    time.sleep(1)
    m.eval();raw=[]
    for tx,ty in ((x,y),(xx,yy)):
        pred=[]
        for j in range(0,len(tx),64):
            h,_=m.features(torch.from_numpy(tx[j:j+64]));z=F.linear(h[torch.from_numpy(ty[j:j+64])!=-100],m.parent.core.emb.weight)
            pred.extend(z.argmax(1).reshape(-1,4).tolist())
        raw.append(np.array(pred,dtype=np.int16))
    np.savez_compressed(P/f'blind-{seed}-{tag}.npz',before=raw[0],after=raw[1])
if __name__=='__main__':
    tasks=[(s,tag,k,p) for s in S for tag,k,p in [('parent',24,8),('gqa',24,8),(f'confirm-{s}-0',24,8),(f'confirm-{s}-1',96,32),(f'confirm-{s}-2',24,8),(f'axis-{s}-24-32',24,32),(f'axis-{s}-96-8',96,8)]]
    tasks += [(9517,f'epoch-{k}-{p}-{rate}',k,p) for k,p,rate in [(24,8,.0005),(96,32,.0005),(24,8,.003)]]
    with ProcessPoolExecutor(3) as ex:list(ex.map(job,tasks))
