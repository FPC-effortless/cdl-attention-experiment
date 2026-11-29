"""Frozen final-head controls: amplify digit contrasts or reduce FF residuals."""
from causal_fit import *
@torch.inference_mode()
def run(seed):
    _,(_,ws)=s.old.split(seed);cases=[(w,f) for w in ws for f in range(4) if s.old.parity(w,f)==1]
    cases=[cases[i] for i in np.random.default_rng(2021).choice(len(cases),96,replace=False)]
    out={}
    for mode in ('native','digit_contrast','ff0','ff1','both'):
        m=s.setup(seed,False).eval()
        for j,l in enumerate(m.parent.core.blocks):
            if mode in (f'ff{j}','both'):
                l.ff[-1].weight.mul_(.25);l.ff[-1].bias.mul_(.25)
        scores=[]
        for j in range(0,len(cases),8):
            rows=sum([examples(w,f,s.NAMES,s.FAMILIES[f],2,7000+j+k) for k,(w,f) in enumerate(cases[j:j+8])],[])
            x=s.old.ids([t for t,_ in rows]);y=torch.tensor([v for _,v in rows]);other=torch.arange(len(x)).reshape(-1,2,4).flip(1).flatten()
            cut=rows[0][0].index('What code');_,st=m(x[:,:cut],carry=True)
            z=m(x[:,cut:],state=st)[:,-1]
            ls=list(st[0]);h,B=ls[0];ls[0]=h,torch.cat([B[:,:8],B[other,8:]],1)
            a=m(x[:,cut:],state=(ls,*st[1:]))[:,-1]
            # Positive scaling of output digit contrasts leaves their relative order fixed.
            if mode=='digit_contrast':
                for logits in (z,a):
                    ds=logits[:,48:52];ds.copy_(ds.mean(1,keepdim=True)+8*(ds-ds.mean(1,keepdim=True)))
            idx=torch.arange(len(y));mask=(y!=y[other])&(idx%8<4)
            gap=(a[idx,y[other]]-a[idx,y])-(z[idx,y[other]]-z[idx,y])
            scores.append([int((z.argmax(1)==y).reshape(-1,4).all(1).sum()),int((z.argmax(1)==y).sum()),int((a.argmax(1)[mask]==y[other][mask]).sum()),gap[mask].sum().item(),int(mask.sum())])
        out[mode]=np.sum(scores,0).tolist()
    (ROOT/f'scale-{seed}.json').write_text(json.dumps(out))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,s.SEEDS))
