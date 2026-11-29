from exp034 import *
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m=base(seed);l=m.m.parent.core.blocks[0];out={}
    for mark in ('Log','Note','Desk','Local file','Local note','New file','Local File','File'):
        rows=[]
        for w,n,p in panel():
            for src in (0,1):
                for j in (0,4):rows.append(change(make_rows(w,n,p,src,'match','far')[j][0],mark))
        vals=[]
        for off in range(0,len(rows),48):
            texts=rows[off:off+48];t=texts[0];x=s.old.ids(texts);emb=F.normalize(l.encoder(m.m.parent.core.emb(x)),dim=-1)
            def word(lo,hi):return F.normalize(sum(emb[:,lo+i].roll(i,-1)*(2 if i==0 else 1) for i in range(hi-lo)),dim=-1)
            rule=word(6,t.index('.'));positions=[]
            for h in list(re.finditer(re.escape(mark)+':',t))[:2]:
                for r in re.finditer(r'[A-Za-z]+',h.group()):
                    positions.append((h.start()+r.start(),h.start()+r.end()))
            chunk=[]
            for lo,hi in positions:
                _,before=m(x[:,:hi],carry=True);_,after=m(x[:,hi:hi+1],state=before,carry=True)
                a=before[0][0][0][2];b=after[0][0][0][2];v=word(lo,hi)
                chunk.append(torch.stack(((a-b).abs().amax(1),F.cosine_similarity(b,v),F.cosine_similarity(b,rule),F.cosine_similarity(a,rule)),1))
            vals.extend(torch.stack(chunk,1).tolist())
        out[mark]=vals
    dump(f'audit-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
