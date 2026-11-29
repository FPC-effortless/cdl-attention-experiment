"""Matched read-address-only continuation with training-time owner-key targets."""
from byteprobe import *
import re
def fit(job):
    seed,weight=job;torch.set_num_threads(1);m=build(seed,35,8);m.requires_grad_(False)
    layer=m.parent.m.parent.core.blocks[0];layer.readaddr.requires_grad_(True)
    env=type(layer).forward.__globals__;fn=env['delta'];opt=torch.optim.AdamW(layer.readaddr.parameters(),lr=.0005,weight_decay=.001)
    for rows in examples(seed+39000):
        x=s.old.ids([t for t,y in rows]);y=torch.tensor([y for t,y in rows]);positions=[]
        for text,_ in rows:
            name=text.split('What code for ')[1].rstrip('?')
            positions.append(re.search(r'\b'+re.escape(name)+r':([0-3])',text).start(1))
        saved=[]
        def trace(k,v,q,g,b):
            saved.append((k[torch.arange(len(x)),positions].detach(),q[:,-1]));return fn(k,v,q,g,b)
        try:env['delta']=trace;z=m(x)[:,-1]
        finally:env['delta']=fn
        k,q=saved[0];loss=F.cross_entropy(z,y)+weight*(1-F.cosine_similarity(k,q,dim=-1)).mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(layer.readaddr.parameters(),1.);opt.step()
    result=evaluate(m,read(PRE/'fresh.json'))
    (DEST/f'align-{seed}-{weight}.json').write_text(json.dumps(result))
    torch.save(layer.readaddr.state_dict(),DEST/f'align-{seed}-{weight}.pt')
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        for weight in (0.,.1,1.):list(ex.map(fit,[(s,weight) for s in SEEDS]))
