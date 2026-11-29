"""Matched short-budget from-scratch architectures, evaluated independently of the pretrained specialists."""
from study import *
from controls import build_control
from contextual import patch

def run(job):
    seed,arch=job
    m=build_control(arch,seed)
    if arch=='A':patch(m,2)
    opt=torch.optim.AdamW(m.parameters(),lr=.00035,betas=(.9,.95))
    for w,ns,_,src in itertools.islice(stream(seed),128):
        rows=make_rows(w,ns,PAIRS[0],src,'match','near')
        z,y=s.old.forward(m,rows);loss=F.cross_entropy(z,y)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    records=seal_panel()
    out={'parameters':sum(p.numel() for p in m.parameters())}
    for keyname,ps,fresh in [('familiar',PAIRS[:1],False),('names',PAIRS[:1],True),('joint',HELD[1:],True)]:
        out[keyname]=evaluate(m,'match','near',records,ps,fresh)
    (ROOT/f'scratch-{seed}-{arch}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(2) as pool:list(pool.map(run,itertools.product(SEEDS[:2],('A','GQA','GRU'))))
