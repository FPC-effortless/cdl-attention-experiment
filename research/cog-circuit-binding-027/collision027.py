"""Measure owner-specific projected changes from later writes in first-layer background memory."""
from binding027 import *
@torch.inference_mode()
def collision(job):
    seed,tag=job;m=restore(seed,tag);l=m.parent.core.blocks[0]
    records,pairs,_=held();out=[]
    for i in range(0,len(records),8):
        texts=[]
        for j,(w,ns) in enumerate(records[i:i+8],i):
            g=make_rows(w,ns,pairs[j],0,'match','far')
            texts.extend(t for t,y in g[:4])
        x=s.old.ids(texts)
        local,_,_=m.parent.local(x,m.parent.core.emb)
        queries=F.normalize(l.readaddr(l.norm(local[:,-1]))[:,8:],dim=-1)
        if getattr(l,'sparse',False):queries=l.sparsify(queries)
        for owner in (2,3):
            start=texts[0].index(pairs[i][0]+':')
            for _ in range(owner-1):start=texts[0].index('Log: ',start+1)
            digit=texts[0].index(':',start+5)+1
            assert texts[0][digit].isdigit()
            _,pre=m(x[:,:digit],carry=True);_,post=m(x[:,digit:digit+1],state=pre,carry=True)
            diff=post[0][0][1][:,8:]-pre[0][0][1][:,8:]
            displacement=(queries[:,None,:]@diff).squeeze(1).norm(dim=1).reshape(-1,4)
            out.extend([[owner,*row] for row in displacement.tolist()])
    (ROOT/f'collision-{seed}-{tag}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    while not (ROOT/'selection.json').exists():time.sleep(2)
    with ProcessPoolExecutor(2) as ex:list(ex.map(collision,itertools.product(SEEDS,('000','100','011','111'))))
