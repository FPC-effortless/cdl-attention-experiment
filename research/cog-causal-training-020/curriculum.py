"""Single-person and two-person binding warmup, with a full-task update control."""
from causal_fit import *
def simpler(rows,k):
    out=[]
    for i,(t,y) in enumerate(rows):
        prefix,q=t.split('What code')
        records=prefix.split('. ')[:2]
        person=q.split()[-1][:-1]
        # Ask about the original recorded value on the shortened passage.
        record=next(item for item in records if f'{person}:' in item)
        seq=record if k==1 else '. '.join(records)
        out.append((seq+'. What code'+q,ord(record[-1])))
    return out
def run(job):
    seed,mode=job;m=s.setup(seed,False)
    rng=np.random.default_rng(seed+2000);pool,_=s.old.split(seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.0004,betas=(.9,.95))
    for step in range(384):
        w=pool[rng.integers(len(pool))];f=2*int(rng.integers(2))+w[5]%2
        ns=tuple(rng.choice(s.TRAIN_NAMES,4,replace=False)) if rng.random()<.5 else s.NAMES
        words=SOURCE[rng.integers(len(SOURCE))] if rng.random()<.5 else s.FAMILIES[f]
        n=2 if rng.random()<.75 else 0
        rows=examples(w,f,ns,words,n,int(rng.integers(2**31)))
        if mode=='curriculum' and step<160:rows=simpler(rows,1 if step<64 else 2)
        loss=forward(m,rows,'transplant');opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        if step in (63,159,383):
            with torch.inference_mode():
                count=0; total=0
                _,(ws,_)=s.old.split(seed)
                m.eval()
                for j,w0 in enumerate(ws[:32]):
                    test=examples(w0,0,s.NAMES,s.FAMILIES[0],0,j)
                    z,y=s.old.forward(m,simpler(test,1));count+=(z.argmax(1)==y).sum().item();total+=len(y)
                (ROOT/f'bind-{seed}-{mode}-{step+1}.json').write_text(json.dumps([count,total]))
                m.train()
    torch.save(m.state_dict(),ROOT/f'{seed}-{mode}-0.pt')
    (ROOT/f'audit-{seed}-{mode}-0.json').write_text(json.dumps(s.assess(m,seed,True,True)))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(5) as ex:list(ex.map(run,[(seed,mode) for seed in s.SEEDS for mode in ('full','curriculum')]))
