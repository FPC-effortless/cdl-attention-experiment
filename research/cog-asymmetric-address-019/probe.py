"""Frozen-bank interventions, balanced key geometry and out-of-grid digit probes."""
from search19 import *
from collections import defaultdict
def scalar_corr(x,y):
    return float(np.corrcoef(x,y)[0,1]) if np.std(x)>1e-10 and np.std(y)>1e-10 else None

@torch.inference_mode()
def run(seed):
    m=s.setup(seed,False).eval()
    p=m.parent;l=p.core.blocks[0]
    def terms(x,tail=None):
        h,_,ax=p.local(x,p.core.emb,tail);u=l.norm(h)
        k=F.normalize(l.address(u)[...,8:],dim=-1)
        q=F.normalize(l.readaddr(u)[...,8:],dim=-1)
        g=l.write(u).squeeze(-1).sigmoid().square()*(ax[0].argmax(-1)==0)
        return k,q,g,l.payload(u).tanh()
    d={}
    for label,ns in [('base',s.NAMES),('fresh',('Jay','Kim','Pam','Roy'))]:
        ks=[]
        for prefix in ('Log: ','File: ','Tale: '):
            x=s.old.ids([prefix+n+':'+str(v) for n in ns for v in range(4)])
            ks.append(terms(x)[0][:,-1].reshape(4,4,-1))
        k=ks[0]
        a,b=torch.where(~torch.eye(4,dtype=torch.bool))
        km=k.flatten(0,1);sv=torch.linalg.svdvals(km-km.mean(0))
        # Nearest identity centroid using three digits, classify the fourth.
        hits=[]
        for v in range(4):
            train=F.normalize(k[:,[i for i in range(4) if i!=v]].mean(1),dim=-1)
            hits.extend((k[:,v]@train.T).argmax(1).eq(torch.arange(4)).tolist())
        d[label]=dict(same_digit_other_entity=(k[a]*k[b]).sum(-1).mean().item(),
                 same_entity_other_digit=(k[:,a]*k[:,b]).sum(-1).mean().item(),
                 centered_effective_rank=(sv.square().sum().square()/sv.pow(4).sum()).item(),
                 identity_correct=sum(hits),n=16,context_max_abs=max((kk-k).abs().max().item() for kk in ks))
    _,panels=s.old.split(seed)
    features=[[],[]];samples=[]
    max_gate=0;maxerr=0
    for fold,ws in enumerate(panels):
        rng=np.random.default_rng(1903)
        cases=[(w,f) for w in ws for f in range(4) if s.old.parity(w,f)==1]
        for j in range(0,len(cases),10):
            rows=sum([s.render(w,f,s.NAMES,s.FAMILIES[f],2,rng) for w,f in cases[j:j+10]],[])
            x=s.old.ids([t for t,y in rows])
            cut=rows[0][0].index("What code")
            _,st=m(x[:,:cut],carry=True)
            bank=st[0][0][1][:,8:]
            q=terms(x[:,cut:],st[1])[1][:,-1]
            msg=(q[:,None]@bank).squeeze(1)
            pred=m(x[:,cut:],state=st)[:,-1].argmax(1)
            for i,(t,y) in enumerate(rows):
                features[fold].append((t.split()[-1][:-1],y-48,bank[i].flatten().numpy(),msg[i].numpy(),int(pred[i]==y)))
            if fold==0:continue
            k,q,g,v=terms(x[:,:cut])
            B=torch.zeros_like(bank)
            for t in range(cut):
                old=(k[:,t,None]@B).squeeze(1)
                current=(q[:,t,None]@B).squeeze(1)
                delta=v[:,t]-old
                if 48<=int(x[0,t])<=51:
                    for i in range(len(rows)):
                        samples.append([t,int(x[i,t]),g[i,t].item(),current[i].norm().item(),old[i].norm().item(),delta[i].norm().item()])
                    # Native state API: replace only the pre-digit background bank; keep all other state.
                    if j==0:
                        _,before=m(x[:,:t],carry=True)
                        (_,after)=m(x[:,t:t+1],state=before,carry=True)
                        layers=list(before[0]);hidden,mat=layers[0]
                        layers[0]=(hidden,torch.cat([mat[:,:8],torch.zeros_like(mat[:,8:])],1))
                        changed=(layers,*before[1:])
                        _,zero=m(x[:,t:t+1],state=changed,carry=True)
                        # Reconstruct both actual outputs at native precision.
                        inserted=g[:,t,None,None]*k[:,t,:,None]*v[:,t,None]
                        maxerr=max(maxerr,(zero[0][0][1][:,8:]-inserted).abs().max().item())
                        predB=B+g[:,t,None,None]*k[:,t,:,None]*delta[:,None]
                        maxerr=max(maxerr,(after[0][0][1][:,8:]-predB).abs().max().item())
                        dg=terms(x[:,t:t+1],before[1])[2]-terms(x[:,t:t+1],changed[1])[2]
                        max_gate=max(max_gate,dg.abs().max().item())
                B=B+g[:,t,None,None]*k[:,t,:,None]*delta[:,None]
            assert (B-bank).abs().max()<.001
    data=np.array(samples)
    d['gate']=dict(n=len(data),corr_q_energy=scalar_corr(data[:,2],data[:,3]),corr_k_energy=scalar_corr(data[:,2],data[:,4]),corr_innovation=scalar_corr(data[:,2],data[:,5]),bank_clamp_gate_delta=max_gate,write_replay_max_error=maxerr)
    d['positions']={str(int(t)):[scalar_corr(data[data[:,0]==t,2],data[data[:,0]==t,k]) for k in (3,4,5)] for t in np.unique(data[:,0])}
    d['decode']={}
    for feature in (2,3):
        total=np.zeros(4)
        for name in s.NAMES:
            tr,te=[[row for row in fold if row[0]==name] for fold in features]
            A,X=[np.array([r[feature] for r in rr],dtype=float) for rr in (tr,te)]
            mean=A.mean(0);A-=mean;X-=mean
            y,z=[np.array([r[1] for r in rr]) for rr in (tr,te)]
            Y=np.eye(4)[y];G=A.T@A
            inv=np.linalg.solve(G+np.eye(len(G))*max(1e-12,np.trace(G)/len(G)*.01),A.T)
            def hits(target):return ((X@inv@target+target.mean(0)).argmax(1)==z).sum()
            total+=[hits(Y),hits(np.random.default_rng(91).permutation(Y)),sum(rr[4] for rr in te),len(z)]
        d['decode'][str(feature)]=total.astype(int).tolist()
    (ROOT/f"probe-{seed}.json").write_text(json.dumps(d,indent=2))
if __name__=="__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,s.SEEDS))
