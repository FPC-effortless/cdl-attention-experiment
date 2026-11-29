"""Training-only supervision of byte-boundary selection and key separation in the hard register."""
from binding027 import *
def fit_more(job):
    seed,anchors,contrast=job;code='011';m=restore(seed,code);opt=optimizer(m)
    layer=m.parent.core.blocks[0];cache={}
    def hook(k):
        def save(module,args,out):cache[k]=out
        return save
    hooks=[getattr(layer,k).register_forward_hook(hook(k)) for k in ('load_key','sample_match','encoder')]
    for w,ns,p,lexdraw,posdraw,q in training(seed+2700)[128:320]:
        pair=p if lexdraw<.75 else ('File','Tale')
        pos='far' if posdraw<.5 else 'near'
        rows=[g[j] for src in (0,1) for g in [make_rows(w,ns,pair,src,'match',pos)] for j in (0,q,4,4+q)]
        rule_idx=[];source_idx=[]
        for i,(t,y) in enumerate(rows):
            rule_idx.append(t.index('Rule: ')+9);source_idx.append(t.index(pair[i//4]+':')+3)
        m.train();z,y=s.old.forward(m,rows)
        gap=(z[:,y[0]]-z[:,y[2]]).reshape(2,4)
        loss=F.cross_entropy(z,y)+.25*F.softplus(2.-(gap[:,0]-gap[:,2])).mean()
        ix=torch.arange(len(rows))
        if anchors:
            for k,ends in [('load_key',rule_idx),('sample_match',source_idx)]:
                logits=cache[k].squeeze(-1)
                positive=torch.zeros_like(logits,dtype=torch.bool);positive[ix,ends]=True
                loss=loss+.5*(F.softplus(-logits[positive]).mean()+F.softplus(logits[~positive]).mean())
        if contrast:
            keys=F.normalize(cache['encoder'],dim=-1)
            sim=(keys[ix,rule_idx]*keys[ix,source_idx]).sum(-1).reshape(2,4)
            loss=loss+F.relu(.6-sim[:,0]+sim[:,2]).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    for h in hooks:h.remove()
    tag=f'aux{anchors}{contrast}'
    torch.save(m.state_dict(),ROOT/f'{seed}-{tag}.pt')
    d=measure(m,panels()[0],DEV)
    (ROOT/f'dev-{seed}-{tag}.json').write_text(json.dumps(d,separators=(',',':')))
def check_more(job):
    seed,tag=job
    # Additional variants continue exactly the 011 architecture.
    m=model(seed,'011');m.load_state_dict(torch.load(ROOT/f'{seed}-{tag}.pt',weights_only=True));m.eval()
    d=measure(m,panels()[1],TEST)
    (ROOT/f'test-{seed}-{tag}.json').write_text(json.dumps(d,separators=(',',':')))
    records,pairs,similar=held();out={};diag={}
    for label,words in [('random',pairs),('one_letter',similar)]:
        for pos in ('near','far'):
            k=label+'_'+pos
            out[k]=evaluate(m,'match',pos,records,words,True)
            diag[k]=internals(m,records,words,pos)
    with torch.no_grad():m.parent.core.blocks[0].strength.zero_()
    out['ablate_random_far']=evaluate(m,'match','far',records,pairs,True)
    (ROOT/f'held-{seed}-{tag}.json').write_text(json.dumps(dict(out=out,diag=diag),separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    while not all((ROOT/f'dev-{seed}-011.json').exists() for seed in SEEDS):time.sleep(2)
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(fit_more,itertools.product(SEEDS,(0,1),(0,1))))
        list(ex.map(check_more,itertools.product(SEEDS,('aux00','aux01','aux10','aux11'))))
