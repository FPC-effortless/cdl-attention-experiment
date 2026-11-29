from fit033 import *
from marker032 import panel
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m=model(seed);l=m.parent.core.blocks[0];out={}
    for mark in ('Log','Note','Memo','Tag'):
        vals=[]
        for w,ns,p in panel():
            for src in (0,1):
                texts=[change(make_rows(w,ns,p,src,'match','far')[i][0],mark) for i in (0,4)]
                x=s.old.ids(texts);emb=F.normalize(l.encoder(m.parent.core.emb(x)),dim=-1)
                def encoded(a,b):return F.normalize(sum(emb[:,a+i].roll(i,-1)*(l.prefix_weight if i==0 else 1.) for i in range(b-a)),dim=-1)
                rule=texts[0].index('.');rk=encoded(6,rule);events=[r.end()-1 for r in re.finditer(mark+':',texts[0])][:2]
                row=[]
                for e in events:
                    mk=encoded(e-len(mark),e);_,prev=m(x[:,:e],carry=True);_,after=m(x[:,e:e+1],state=prev,carry=True)
                    pre=prev[0][0][2];post=after[0][0][2];row.append(torch.stack(((pre-post).abs().amax(1),F.cosine_similarity(post,mk),F.cosine_similarity(post,rk),F.cosine_similarity(pre,rk)),1).tolist())
                vals.append(row)
        out[mark]=vals
    dump(f'trace-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
