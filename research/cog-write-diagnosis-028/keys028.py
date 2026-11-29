"""Compare true-boundary key separability with hard four-letter and seven-letter pairs."""
from held028 import *
@torch.inference_mode()
def probe(job):
    seed,code=job;m=load(seed,code);l=m.parent.core.blocks[0]
    records,short,long=cases();out={}
    for label,pairs in [('short',short),('long',long)]:
        vals=[]
        for i in range(0,len(records),8):
            texts=[];r=[];a=[]
            for j,(w,ns) in enumerate(records[i:i+8],i):
                pair=pairs[j]
                for src in (0,1):
                    group=make_rows(w,ns,pair,src,'match','far')
                    for q in (0,4):
                        t=group[q][0];texts.append(t);r.append(t.index('Rule: ')+6);a.append(t.index(pair[src]+':'))
            x=s.old.ids(texts);h,_,_=m.parent.local(x,m.parent.core.emb)
            embed=m.parent.core.emb(x) if getattr(l,'accumulate',False) else l.norm(h)
            z=F.normalize(l.encoder(embed),dim=-1);ix=torch.arange(len(texts));length=len(pairs[i][0])
            def word(at):
                at=torch.tensor(at)
                if not getattr(l,'accumulate',False):return z[ix,at+length-1]
                return F.normalize(sum(z[ix,at+b].roll(b,-1) for b in range(length)),dim=-1)
            sim=(word(r)*word(a)).sum(-1);vals.extend(sim.reshape(-1,2).tolist())
        out[label]=vals
    (ROOT/f'keys-{seed}-{code}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(2) as ex:
        for c in ('101','201'):
            while not all((ROOT/f'dev-{s}-{c}.json').exists() for s in SEEDS):time.sleep(2)
            list(ex.map(probe,[(s,c) for s in SEEDS]))
