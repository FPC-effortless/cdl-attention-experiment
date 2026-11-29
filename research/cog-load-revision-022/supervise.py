"""Can direct training make the revision write depend on a source several bytes earlier?"""
from contextual import *
def run(job):
    seed,alpha,aux=job;m=patch(model(seed,'revision'),alpha)
    rng=np.random.default_rng(22807+seed);opt=torch.optim.AdamW(m.parameters(),lr=.0002,betas=(.9,.95))
    l=m.parent.core.blocks[0];p=m.parent
    for step in range(320):
        w=worlds(1,rng)[0];ns=names(rng) if rng.random()<.4 else s.NAMES
        roles=s.FAMILIES[int(rng.integers(len(s.FAMILIES)))]
        rows=[]
        for src,tok in zip(('File','Tale'),roles):
            rows += [(t.replace(src+':',tok+':'),y) for t,y in render(w,ns,'facts',src)]
        x=s.old.ids([t for t,y in rows]);y=torch.tensor([y for t,y in rows])
        z=m(x)[:,-1];loss=F.cross_entropy(z,y)
        if aux:
            # Match both source variants at the revision digit; no model input is altered.
            digit=[i for i,c in enumerate(rows[0][0]) if c.isdigit()][2]
            h,_,_=p.local(x[:,:digit+1],p.core.emb);u=l.norm(h);a,g=l.inp(u).chunk(2,-1)
            g=.5+.49*g.sigmoid();g=g.unflatten(-1,(D//2,2)).mean(-1,keepdim=True).expand(*g.shape[:-1],D//2,2).flatten(-2)
            r,_=scan(a.tanh(),g)
            raw=l.write(u[:,-1]+alpha*r[:,-1])[:,0]
            target=torch.tensor([1.]*4+[0.]*4)
            loss+=.5*F.binary_cross_entropy_with_logits(raw,target)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    tag=f'gate-{seed}-{alpha}-{aux}';torch.save(m.state_dict(),ROOT/(tag+'.pt'))
    evaluate(seed,alpha,aux,m)
def evaluate(seed,alpha,aux,m=None):
    tag=f'gate-{seed}-{alpha}-{aux}'
    if m is None:
        m=patch(model(seed,'revision'),alpha)
        m.load_state_dict(torch.load(ROOT/(tag+'.pt'),weights_only=True))
    l=m.parent.core.blocks[0];p=m.parent
    out={'historical':s.assess(m,seed,True,True)}
    from disjoint import panel
    ws,rosters=panel()
    # Fresh lexical worlds are independent of the 022 primary training stream.
    for label,nslist in [('known',[s.NAMES]*len(ws)),('fresh',rosters)]:
        records=[sum([render(w,ns,'facts',role) for role in ('File','Tale')],[]) for w,ns in zip(ws,nslist)]
        flags=[];gate=[]
        with torch.inference_mode():
            m.eval()
            for j in range(0,len(records),12):
                rows=sum(records[j:j+12],[]);x=s.old.ids([t for t,y in rows]);y=torch.tensor([y for t,y in rows])
                z=m(x)[:,-1];flags+=(z.argmax(1)==y).reshape(-1,8).int().tolist()
                digit=[i for i,c in enumerate(rows[0][0]) if c.isdigit()][2]
                _,st=m(x[:,:digit+1],carry=True)
                h,_,ax=p.local(x[:,:digit+1],p.core.emb);u=l.norm(h[:,-1])+alpha*st[0][0][0]
                eff=l.write(u).squeeze(-1).sigmoid().square()*(ax[0][:,-1].argmax(1)==0)
                gate+=eff.reshape(-1,8)[:,[0,4]].tolist()
        out[label]=dict(flags=flags,mean_gate=np.mean(gate,0).tolist())
    (ROOT/(tag+'.json')).write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(5) as ex:list(ex.map(run,itertools.product(SEEDS,(0,2),(0,1))))
