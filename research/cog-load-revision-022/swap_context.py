from disjoint import *
from source_effect import setbank
@torch.inference_mode()
def check(job):
    seed,start,alpha=job;tag=f'ctx-{{}}-{start}-{alpha}'
    while not file_for(seed,tag).exists():time.sleep(2)
    m=restore(seed,start,tag);p=m.parent;l=p.core.blocks[0];ws,_=panel();out={}
    for label,ns in [('known',s.NAMES),('fresh',FRESH)]:
        flags={};tele=[]
        for j in range(0,96,12):
            rows=[render(w,ns,'facts',role)[0] for w in ws[j:j+12] for role in ('File','Tale')]
            x=s.old.ids([t for t,y in rows]);y=torch.tensor([y for t,y in rows])
            src=rows[0][0].index('File');pos=rows[0][0].index(':',src+5)+1
            _,pre=m(x[:,:pos],carry=True);_,post=m(x[:,pos:pos+1],state=pre,carry=True)
            B=pre[0][0][1][:,8:];P=post[0][0][1][:,8:]
            h,_,ax=p.local(x[:,pos:pos+1],p.core.emb,pre[1])
            u=l.norm(h[:,0]);w=u+alpha*post[0][0][0]
            k=F.normalize(l.address(w)[:,8:],dim=1);g=l.write(w).sigmoid().square()*(ax[0][:,0].argmax(1)==0)[:,None]
            v=l.payload(w).tanh();other=torch.arange(len(x)).reshape(-1,2).flip(1).flatten()
            for name,ix in [('self',torch.arange(len(x))),('other',other)]:
                ki=k[ix,:,None];b=B+ki*((v[ix]-(ki.transpose(1,2)@B).squeeze(1))*g[ix])[:,None,:]
                if name=='self':assert (b-P).abs().max()<.0001
                z=m(x[:,pos+1:],state=setbank(post,b))[:,-1];idx=torch.arange(len(y))
                flags.setdefault(name,[]).extend(torch.stack([(z.argmax(1)==y).float(),z[idx,y]-z[idx,y[other]]],1).reshape(-1,2,2).tolist())
            tele.extend(torch.stack([(k[::2]-k[1::2]).norm(dim=1),(v[::2]-v[1::2]).norm(dim=1),(g[::2]-g[1::2])[:,0].abs()],1).tolist())
        out[label]=dict(flags=flags,mean=np.mean(tele,0).tolist())
    (ROOT/f'swap-{seed}-{start}-{alpha}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(check,itertools.product(SEEDS,('owner','revision'),(0,.5,2))))
