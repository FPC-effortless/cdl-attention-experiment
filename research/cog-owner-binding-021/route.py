"""Read native gates and bank messages, and measure an isolated digit-write replay."""
from owners import *
@torch.inference_mode()
def run(job):
    seed,tag=job;m=start(seed).eval()
    if tag!='parent':m.load_state_dict(torch.load(ROOT/(tag+'.pt'),weights_only=True))
    p=m.parent;l=p.core.blocks[0];out={}
    def features(seed0):
        rng=np.random.default_rng(seed0);groups=[quartet(*roster(rng,True),*rng.choice(4,2,replace=False)) for _ in range(120)]
        chunks=[]
        for j in range(0,len(groups),12):
            rows=sum(groups[j:j+12],[]);x=s.old.ids([t for t,_ in rows]);target=torch.tensor([v-48 for _,v in rows])
            idx=[i for i,c in enumerate(rows[0][0]) if c.isdigit()]
            h,_,ax=p.local(x,p.core.emb);u=l.norm(h);k=F.normalize(l.address(u[:,idx])[:,:,8:],dim=-1)
            q=F.normalize(l.readaddr(u[:,-1])[:,8:],dim=-1);role=(ax[0].argmax(-1)==0)
            val=l.payload(u[:,idx]).tanh()
            g=l.write(u[:,idx]).squeeze(-1).sigmoid().square()*role[:,idx]
            dots=(k*q[:,None]).sum(-1);digs=x[:,idx]-48
            pick=digs.gather(1,dots.argmax(1)[:,None])[:,0]
            cut=rows[0][0].index('What code');_,st=m(x[:,:cut],carry=True);z,fin=m(x[:,cut:],state=st,carry=True)
            before=(q[:,None]@st[0][0][1][:,8:]).squeeze(1);after=(q[:,None]@fin[0][0][1][:,8:]).squeeze(1)
            def replay(effective):
                B=torch.zeros_like(st[0][0][1][:,8:])
                for t in (0,1):
                    key=k[:,t,:,None];prev=(key.transpose(1,2)@B).squeeze(1)
                    B=B+key*((val[:,t]-prev)*effective[:,t,None])[:,None,:]
                return (q[:,None]@B).squeeze(1)
            chunks.append([a.numpy() for a in [target,before,after,replay(g),replay(torch.ones_like(g)),pick,z[:,-1].argmax(1)-48,role[:,-1],g.mean(1),role[:,idx].float().mean(1)]])
        return [np.concatenate(a) for a in zip(*chunks)]
    tr=features(2172);te=features(2173)
    for j,key in enumerate(('native_before','native_after','digit_writes','unit_digit_writes'),1):
        A,X=tr[j].astype(float),te[j].astype(float);mean=A.mean(0);A-=mean;X-=mean
        G=A.T@A;reg=max(np.trace(G)/len(G)*.01,1e-12)
        pred=(X@np.linalg.solve(G+np.eye(len(G))*reg,A.T@np.eye(4)[tr[0]])).argmax(1)
        hit=pred==te[0];out[key]=[int(hit.sum()),int(hit.reshape(-1,4).all(1).sum())]
    for j,key in [(5,'address_select'),(6,'native_answer')]:
        hit=te[j]==te[0];out[key]=[int(hit.sum()),int(hit.reshape(-1,4).all(1).sum())]
    out.update(question_background=float(te[7].mean()),digit_strength=float(te[8].mean()),digit_background=float(te[9].mean()))
    (ROOT/f'route-{seed}-{tag}.json').write_text(json.dumps(out))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,[(seed,t.format(seed)) for t in sys.argv[1:] for seed in s.SEEDS]))
