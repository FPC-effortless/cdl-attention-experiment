"""Cross question identity and background-bank ablations on identical passages."""
from search19 import *
from collections import defaultdict
@torch.inference_mode()
def run(seed):
    m=s.setup(seed,False).eval()
    _,(_,ws)=s.old.split(seed)
    cases=[(w,f) for w in ws for f in range(4) if s.old.parity(w,f)==1]
    rng=np.random.default_rng(1903);out=defaultdict(list)
    for j in range(0,len(cases),12):
        rows=sum([s.render(w,f,s.NAMES,s.FAMILIES[f],2,rng) for w,f in cases[j:j+12]],[])
        x=s.old.ids([t for t,y in rows]);y=torch.tensor([y for t,y in rows]).reshape(-1,2)
        cut=rows[0][0].index('What code')
        _,state=m(x[:,:cut],carry=True)
        for mode in ('native','zero_background','permuted_background'):
            layers=list(state[0]);h,bank=layers[0]
            B=bank[:,8:]
            if mode=='zero_background':B=torch.zeros_like(B)
            if mode=='permuted_background':B=B.roll(4,0)
            layers[0]=h,torch.cat([bank[:,:8],B],1)
            z=m(x[:,cut:],state=(layers,*state[1:]))[:,-1]
            pred=z.argmax(-1).reshape(-1,2)
            valid=y[:,0]!=y[:,1]
            a,b=y[valid].T;v=z.reshape(-1,2,z.size(-1))[valid];idx=torch.arange(len(a))
            margin=v[idx,0,a]-v[idx,0,b]-v[idx,1,a]+v[idx,1,b]
            out[mode].append([len(a),int((pred[valid,0]!=pred[valid,1]).sum()),int((pred[valid]==y[valid]).all(1).sum()),float(margin.sum()),int((pred==y).sum()),int(y.numel())])
    (ROOT/f'ablate-{seed}.json').write_text(json.dumps({k:np.sum(v,axis=0).tolist() for k,v in out.items()}))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,s.SEEDS))
