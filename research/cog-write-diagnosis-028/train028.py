from audit028 import *
from study027 import model
from calibrate027 import optimizer,training,measure,panels,DEV,TEST
from delayed import DelayedLayer

def prepare(seed,code):
    m=get_model(seed,'aux00');l=m.parent.core.blocks[0]
    if code[0]!='0':
        l.__class__=DelayedLayer;l.accumulate=code[0]=='2'
        def classify(mod,args):
            x=args[0];last=args[2] if len(args)>2 else None
            before=torch.cat((torch.zeros_like(x[:,:1]) if last is None else last[:,-1:],x[:,:-1]),1)
            def alpha(x):return ((x>=65)&(x<=90))|((x>=97)&(x<=122))
            l.edges=(alpha(before)&~alpha(x)).unsqueeze(-1)
            if l.accumulate:l.raw=m.parent.core.emb(x);l.letters=alpha(x)
        m.parent.local.register_forward_pre_hook(classify)
    if code[1]=='1':
        m.requires_grad_(False);l.load_key.requires_grad_(True);l.sample_match.requires_grad_(True)
    return m

def fit(job):
    seed,code=job;m=prepare(seed,code);l=m.parent.core.blocks[0];opt=optimizer(m)
    cache={}
    def capture(k):
        def save(mod,args,z):cache[k]=z
        return save
    hooks=[getattr(l,k).register_forward_hook(capture(k)) for k in ('load_key','sample_match')]
    for w,ns,p,u,v,q in training(seed+2800)[:192]:
        pair=p if u<.75 else ('File','Tale');pos='far' if v<.5 else 'near'
        rows=[group[j] for src in (0,1) for group in [make_rows(w,ns,pair,src,'match',pos)] for j in (0,q,4,4+q)]
        m.train();z,y=s.old.forward(m,rows)
        gap=(z[:,y[0]]-z[:,y[2]]).reshape(2,4)
        loss=F.cross_entropy(z,y)+.25*F.softplus(2.-(gap[:,0]-gap[:,2])).mean()
        if code[2]=='1':
            for k in ('load_key','sample_match'):
                ends=[(t.index('Rule: ')+9 if k=='load_key' else t.index(pair[i//4]+':')+3)+int(code[0]!='0') for i,(t,_) in enumerate(rows)]
                logits=cache[k].squeeze(-1)
                positive=torch.zeros_like(logits,dtype=torch.bool);positive[torch.arange(len(rows)),ends]=True
                eligible=l.edges.squeeze(-1) if code[0]!='0' else torch.ones_like(positive)
                loss=loss+.5*(F.softplus(-logits[positive]).mean()+F.softplus(logits[eligible&~positive]).mean())
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    for hook in hooks:hook.remove()
    torch.save(m.state_dict(),ROOT/f'{seed}-{code}.pt')
    out=measure(m,panels()[0],DEV)
    (ROOT/f'dev-{seed}-{code}.json').write_text(json.dumps(out,separators=(',',':')))
def select():
    scores={}
    for bits in itertools.product('01',repeat=3):
        code=''.join(bits);arrays=[np.array(json.loads((ROOT/f'dev-{s}-{code}.json').read_text())[k],bool) for s in SEEDS for k in ('near_novel','far_novel')]
        scores[code]=[int(sum(a.all((1,2,3)).sum() for a in arrays)),int(sum(a[:,:,:,0].all((1,2)).sum() for a in arrays)),int(sum(a[:,:,:,0].all(2).sum() for a in arrays))]
    best=max(scores,key=scores.get)
    (ROOT/'selection.json').write_text(json.dumps(dict(best=best,scores=scores)))
    return best
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(5) as ex:
        list(ex.map(fit,[(s,''.join(bits)) for bits in itertools.product('01',repeat=3) for s in SEEDS]))
    select()
