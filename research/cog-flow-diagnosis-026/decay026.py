"""Verify the componentwise recurrent decay law after the two local inputs coincide."""
from train026 import *
@torch.inference_mode()
def trace(job):
    seed,lex,*variant=job;m=build(seed,0)
    path=ROOT/f'{seed}-{variant[0]}.pt' if variant else STAGES/f'long-{seed}-000-fresh-640.pt'
    m.load_state_dict(torch.load(path,weights_only=True));m.eval()
    p=m.parent;l=p.core.blocks[0];d=panels()[1];out={}
    for pos in ('near','far'):
        result=[]
        for i in range(0,len(d),12):
            texts=[];ends=[]
            for j,(w,ns) in enumerate(d[i:i+12],i):
                pair=BASE if lex=='known' else TEST[j%len(TEST)]
                for src in (0,1):
                    rows=make_rows(w,ns,pair,src,'match',pos)
                    for q in (0,4):
                        t=rows[q][0];e=t.index(pair[src]+':')+5
                        ends.append(e);texts.append(t[:e])
            x=s.old.ids(texts);h,_,_=p.local(x,p.core.emb)
            u=l.norm(h);z,raw=l.inp(u).chunk(2,-1)
            g=(.5+.49*raw.sigmoid()).unflatten(-1,(D//2,2)).mean(-1,keepdim=True).expand(*raw.shape[:-1],D//2,2).flatten(-2)
            r,_=scan(z.tanh(),g)
            for n in range(0,len(texts),2):
                diff=(x[n]!=x[n+1]).nonzero().flatten()
                last=int(diff[-1])+4
                assert last<x.size(1)-1 and torch.equal(h[n,last+1:],h[n+1,last+1:])
                initial=r[n,last]-r[n+1,last];end=r[n,-1]-r[n+1,-1]
                pred=initial*g[n,last+1:].prod(0)
                result.append([x.size(1)-last-1,initial.norm().item(),end.norm().item(),(pred-end).abs().max().item()])
        out[pos]=result
    (ROOT/('-'.join(['decay',str(seed),lex,*variant])+'.json')).write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(trace,itertools.product(SEEDS,('known','novel'))))
