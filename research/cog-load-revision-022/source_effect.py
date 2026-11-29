"""Factor and intervene on the native background bank when a revision digit is written."""
from factorial import *
def setbank(state,B):
    layers=list(state[0]);h,bank=layers[0];layers[0]=(h,torch.cat((bank[:,:8],B),1))
    return (layers,*state[1:])
@torch.inference_mode()
def run(job):
    seed,start=job;m=model(seed,start).eval();p=m.parent;l=p.core.blocks[0]
    ws=worlds(96,np.random.default_rng(22701))
    out={}
    for label,ns in [('familiar',s.NAMES),('fresh',FRESH)]:
        scores={};trace=[]
        for j in range(0,len(ws),8):
            batch=ws[j:j+8]
            rows=sum([render(w,ns,'facts',role)[:1] for w in batch for role in ('File','Tale')],[])
            x=s.old.ids([t for t,_ in rows]);y=torch.tensor([v for _,v in rows])
            assert all(a!=b for a,b in zip(y[::2],y[1::2]))
            src=rows[0][0].index('File');pos=rows[0][0].index(':',src+5)+1
            assert (x[:,pos]>=48).all() and (x[:,pos]<=51).all()
            cut=rows[0][0].index('What code')
            _,pre=m(x[:,:pos],carry=True);_,post=m(x[:,pos:pos+1],state=pre,carry=True)
            before=pre[0][0][1][:,8:];after=post[0][0][1][:,8:]
            h,_,ax=p.local(x[:,pos:pos+1],p.core.emb,pre[1])
            u=l.norm(h[:,0]);k=F.normalize(l.address(u)[:,8:],dim=1)
            g=l.write(u).sigmoid().square()*(ax[0][:,0].argmax(1)==0)[:,None];v=l.payload(u).tanh()
            for fac in (g,k,v):assert torch.equal(fac[::2],fac[1::2])
            d=before[::2]-before[1::2];kk=k[::2,:,None]
            exact=d-g[::2,:,None]*kk@(kk.transpose(1,2)@d)
            err=(exact-(after[::2]-after[1::2])).abs().max().item();assert err<.0001
            other=torch.arange(len(x)).reshape(-1,2).flip(1).flatten()
            _,end=m(x[:,pos+1:cut],state=post,carry=True)
            e=end[0][0][1][:,8:]
            for a,b,c in zip(d.flatten(1).norm(dim=1),(after[::2]-after[1::2]).flatten(1).norm(dim=1),(e[::2]-e[1::2]).flatten(1).norm(dim=1)):
                trace.append([a.item(),b.item(),c.item(),err])
            for mode,B in [('native',after),('skip',before),('opposite_source',after[other])]:
                state=setbank(post,B)
                z=m(x[:,pos+1:],state=state)[:,-1];pred=z.argmax(1)
                scores.setdefault(mode,[]).extend((pred==y).reshape(-1,2).int().tolist())
        out[label]=dict(trace=trace,scores=scores)
    (ROOT/f'source-{seed}-{start}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(4) as ex:list(ex.map(run,itertools.product(SEEDS,('owner','revision'))))
