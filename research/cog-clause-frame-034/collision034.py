"""Cross the actual rule source with header identity and case."""
from exp034 import *
@torch.inference_mode()
def audit(seed):
    torch.set_num_threads(1);m=base(seed);l=m.m.parent.core.blocks[0];out={}
    for rule in ('File','Mile','Filo','Book'):
        for header in ('Local file','Local File','Local note','New file'):
            records=panel()[:12]
            texts=[f'Rule: {rule}. {header}: '+n[0]+':0. ' for w,n,p in records]
            t=texts[0];x=s.old.ids(texts);enc=F.normalize(l.encoder(m.m.parent.core.emb(x)),dim=-1)
            def keyvec(lo,hi):return F.normalize(sum(enc[:,lo+i].roll(i,-1)*(l.prefix_weight if i==0 else 1.) for i in range(hi-lo)),dim=1)
            rulev=keyvec(6,t.index('.'));a=t.index(header);rows=[]
            for r in re.finditer('[A-Za-z]+',header):
                lo=a+r.start();hi=a+r.end();_,s0=m(x[:,:hi],carry=True);_,s1=m(x[:,hi:hi+1],state=s0,carry=True)
                before=s0[0][0][0][2];after=s1[0][0][0][2];word=keyvec(lo,hi)
                rows.append([int(((before-after).abs().amax(1)>1e-4).sum()),int((F.cosine_similarity(after,word)>.9999).sum()),int((F.cosine_similarity(after,rulev)>.9999).sum()),float(F.cosine_similarity(word,rulev).mean())])
            out[rule+'|'+header]=rows
    dump(f'collision-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(audit,SEEDS))
