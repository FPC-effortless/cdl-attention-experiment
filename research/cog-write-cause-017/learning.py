"""Randomized training intervention: manipulate the first-byte/role correlation only."""
from factors import *
TRAIN=("ack","ell","ime","ord")
def run_job(job):
    seed,mode=job;m=s.setup(seed,False);train,dev=s.old.split(seed)
    rng=np.random.default_rng(4117);opt=torch.optim.AdamW(m.parameters(),lr=.0003,betas=(.9,.95))
    for step in range(160):
        w=train[rng.integers(len(train))];u=s.old.swap(w);f=2*int(rng.integers(2))+w[5]%2
        a,b=rng.integers(2,size=2);t=int(rng.integers(2))
        base=(TRAIN[a*2],TRAIN[b*2+1])
        # Same four answers, suffixes, facts, update count and prefix marginals.
        # Crossed arm gives each role both prefixes on every update.
        group=[]
        for j,v in enumerate((w,u)):
            flip=0 if mode=="F_trust" else 1 if mode=="T_trust" else j^t
            pair=(("T" if flip else "F")+base[0],("F" if flip else "T")+base[1])
            group+=s.render(v,f,s.NAMES,pair,0,rng)
        m.train();z,y=s.old.forward(m,group);loss=F.cross_entropy(z,y)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    m.eval();test=[(w,f) for w in dev[1] for f in range(4) if s.old.parity(w,f)==1];out={}
    with torch.inference_mode():
        for label in ("F_trust","T_trust","original","unseen"):
            flags=[];direction=[]
            for i in range(0,len(test),12):
                items=[]
                for w,f in test[i:i+12]:
                    a,b=TRAIN[2*(f//2)],TRAIN[2*(f%2)+1]
                    pair=("F"+a,"T"+b) if label=="F_trust" else ("T"+a,"F"+b) if label=="T_trust" else s.TEST_WORDS if label=="unseen" else s.FAMILIES[f]
                    items+=s.render(w,f,s.NAMES,pair,0,rng)
                z,y=s.old.forward(m,items);z=z.reshape(-1,4,z.shape[-1]);y=y.reshape(-1,4);j=torch.arange(len(y));new,old=y[:,0],y[:,2]
                flags.extend((z.argmax(-1)==y).all(1).int().tolist());direction.extend((z[j,0,new]-z[j,0,old]-z[j,2,new]+z[j,2,old]).tolist())
            out[label]=dict(strict=sum(flags),n=len(flags),mean_role_margin=np.mean(direction))
    Path(__file__).with_name(f"fit-{seed}-{mode}.json").write_text(json.dumps(out))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(4) as ex:list(ex.map(run_job,[(seed,mode) for seed in s.SEEDS for mode in ("F_trust","T_trust","crossed")]))
