"""Counterfactual timing interventions for the register. Only used for diagnosis."""
from calibrate027 import *
@torch.inference_mode()
def run_oracle(job):
    seed,tag=job
    m=model(seed,'011');m.load_state_dict(torch.load(ROOT/f'{seed}-{tag}.pt',weights_only=True));m.eval()
    l=m.parent.core.blocks[0]
    records,pairs,similar=held();out={}
    for pos in ('near','far'):
        for mode in ('learned','load','both','reversed'):
            all_flags=[]
            for j in range(0,len(records),8):
                rows=[];ridx=[];sidx=[]
                for i,(w,ns) in enumerate(records[j:j+8],j):
                    for src in (0,1):
                        g=make_rows(w,ns,pairs[i],src,'match',pos)
                        for q in (0,4):
                            t,y=g[q];rows.append((t,y))
                            ridx.append(t.index('Rule: ')+9);sidx.append(t.index(pairs[i][src]+':')+3)
                def force(indices):
                    def hook(mod,args,z):
                        v=torch.full_like(z,-24.)
                        v[torch.arange(len(v)),indices,0]=24.
                        return v
                    return hook
                hooks=[]
                if mode!='learned':hooks.append(l.load_key.register_forward_hook(force(ridx)))
                if mode in ('both','reversed'):hooks.append(l.sample_match.register_forward_hook(force(sidx)))
                if mode=='reversed':l.strength.mul_(-1)
                try:
                    z,y=s.old.forward(m,rows)
                finally:
                    for h in hooks:h.remove()
                    if mode=='reversed':l.strength.mul_(-1)
                all_flags.extend((z.argmax(-1)==y).int().reshape(-1,2,2).tolist())
            out[pos+'_'+mode]=all_flags
    (ROOT/f'oracle-{seed}-{tag}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    while not all((ROOT/f'dev-{seed}-aux11.json').exists() for seed in SEEDS):time.sleep(2)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run_oracle,itertools.product(SEEDS,('aux00','aux11'))))
