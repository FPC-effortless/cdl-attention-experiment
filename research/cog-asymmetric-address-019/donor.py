"""Causal answer direction of the bank difference between matched value-swap worlds."""
from search19 import *
from collections import defaultdict
@torch.inference_mode()
def run(seed):
    m=s.setup(seed,False).eval()
    _,(_,ws)=s.old.split(seed)
    cases=[(w,f) for w in ws for f in range(4) if s.old.parity(w,f)==1]
    out=defaultdict(list)
    for j in range(0,len(cases),12):
        a=[];b=[]
        for n,(w,f) in enumerate(cases[j:j+12]):
            a+=s.render(w,f,s.NAMES,s.FAMILIES[f],2,np.random.default_rng(2900+j+n))
            b+=s.render(s.old.swap(w),f,s.NAMES,s.FAMILIES[f],2,np.random.default_rng(2900+j+n))
        y=torch.tensor([v for _,v in a]);don=torch.tensor([v for _,v in b])
        x=s.old.ids([t for t,_ in a]);xx=s.old.ids([t for t,_ in b])
        cut=a[0][0].index('What code')
        _,sa=m(x[:,:cut],carry=True);_,sb=m(xx[:,:cut],carry=True)
        A=sa[0][0][1][:,8:];B=sb[0][0][1][:,8:]
        validate=y!=don
        for mode,scale in [('native',0),('donor',1),('amplify',10),('reverse',-1)]:
            ls=list(sa[0]);hh,mat=ls[0]
            ls[0]=hh,torch.cat((mat[:,:8],A+scale*(B-A)),1)
            logits=m(x[:,cut:],state=(ls,*sa[1:]))[:,-1]
            ids=torch.arange(len(y))
            margin=logits[ids,don]-logits[ids,y]
            if mode=='native':baseline=margin
            out[mode].extend(torch.stack([margin-baseline,margin,logits.argmax(1)==don],1)[validate].tolist())
    (ROOT/f'donor-{seed}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=="__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,s.SEEDS))
