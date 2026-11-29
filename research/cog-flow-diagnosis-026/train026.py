"""Test trainable retention and paired supervision of the rule-dependent recurrent signal."""
from flow026 import *
from learn025 import training, measure, DEV, F
from model import D,scan
def fit(job):
    seed,slow,align,curr=job
    m=build(seed,0);m.load_state_dict(torch.load(STAGES/f'long-{seed}-000-fresh-640.pt',weights_only=True))
    layer=m.parent.core.blocks[0];cache={}
    if slow:
        # Fixed initialization shift of the existing retention biases. All weights remain trainable.
        with torch.no_grad():layer.inp.bias[D:].add_(1.5)
    if align:
        def remember(mod,args,out):cache['zg']=out
        hook=layer.inp.register_forward_hook(remember)
    opt=torch.optim.AdamW(m.parameters(),lr=.00025,betas=(.9,.95))
    for i,(w,ns,p,u,v,q) in enumerate(training(seed+2600)[:128]):
        pair=BASE if u<.75 else p
        src=i%2;rows=[];indices=[]
        for pos in ('near','far'):
            group=make_rows(w,ns,pair,src,'match',pos)
            for j in (0,q,4,4+q):
                t,y=group[j]
                if curr and pos=='far' and i<64:
                    boundary=t.index('. ')+2
                    split=t.index('. ',boundary)+2
                    t=t[boundary:split]+t[:boundary]+t[split:]
                indices.append(t.index(pair[src]+':')+4);rows.append((t,y))
        m.train();z,y=s.old.forward(m,rows)
        gap=(z[:,y[0]]-z[:,y[2]]).reshape(2,4)
        loss=F.cross_entropy(z,y)+.25*F.softplus(2.-(gap[:,0]-gap[:,2])).mean()
        if align:
            z0,raw=cache['zg'].chunk(2,-1)
            g=(.5+.49*raw.sigmoid()).unflatten(-1,(D//2,2)).mean(-1,keepdim=True).expand(*raw.shape[:-1],D//2,2).flatten(-2)
            r,_=scan(z0.tanh(),g)
            r=r[torch.arange(len(rows)),indices]
            near=(r[0]-r[2]).detach();far=r[4]-r[6]
            loss=loss+.5*(far-near).square().sum()/(.01+near.square().sum())
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if align:hook.remove()
    code=f'{slow}{align}{curr}'
    torch.save(m.state_dict(),ROOT/f'{seed}-{code}.pt')
    scores=measure(m,panels()[0],DEV)
    (ROOT/f'dev-{seed}-{code}.json').write_text(json.dumps(scores,separators=(',',':')))
def choose():
    vals={}
    for arm in itertools.product((0,1),repeat=3):
        code=''.join(map(str,arm))
        arrays=[np.array(json.loads((ROOT/f'dev-{s}-{code}.json').read_text())[k],bool) for s in SEEDS for k in ('far_known','far_novel')]
        vals[code]=[int(sum(a.all((1,2,3)).sum() for a in arrays)),int(sum(a[:,:,:,0].all((1,2)).sum() for a in arrays)),int(sum(a[:,:,:,0].all(2).sum() for a in arrays))]
    best=max(vals,key=vals.get)
    (ROOT/'selection.json').write_text(json.dumps({'best':best,'scores':vals}))
    return best
def test(job):
    seed,arm=job;m=build(seed,0);m.load_state_dict(torch.load(ROOT/f'{seed}-{arm}.pt',weights_only=True))
    d=measure(m,panels()[1],TEST)
    (ROOT/f'test-{seed}-{arm}.json').write_text(json.dumps(d,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(5) as ex:
        list(ex.map(fit,itertools.product(SEEDS,(0,1),(0,1),(0,1))))
        best=choose()
        list(ex.map(test,itertools.product(SEEDS,sorted(set(['000',best,'010','100','001'])))))
