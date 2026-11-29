"""Controlled marker perturbations and strictly causal occupancy modulation."""
from pathlib import Path
import sys,re,json,itertools
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cog-scoped-write-031'))
from mix031 import third
from replicate import second
from load031 import load_candidate
from study031 import SEEDS,np,torch,F,s,make_rows,training,words,key,altlayer,native
@lru_cache(None)
def panel():
    return second(32201,second()+third())
def change(t,mode):
    if mode=='bare':return t.replace('Log: ','')
    if mode in ('earlyNote','lateNote'):
        i=0
        def replace(m):
            nonlocal i
            i+=1
            return 'Note:' if (i<=2)==(mode=='earlyNote') else 'Log:'
        return re.sub('Log:',replace,t)
    if mode=='Note-aligned':return t.replace('Log: ','Note:')
    if mode=='Log-pad':return t.replace('Log:','Log: ')
    return t.replace('Log:',mode+':')
def evaluate(m,records,mode):
    flags=np.zeros((len(records),2,2,4),bool);imm=np.zeros((len(records),2,2,2),bool);groups={}
    for wi,(w,n,p) in enumerate(records):
        for src in (0,1):
            for j,(t,y) in enumerate(make_rows(w,n,p,src,'match','far')):
                jobs=[('f',t)]
                if j%4>=2:
                    logs=list(re.finditer(r'Log: +[A-Za-z]+:[0-3]\. ',t))
                    jobs.append(('i',t[:logs[j%4].end()]+t[t.index('What code for '):]))
                for stage,text in jobs:
                    txt=change(text,mode);groups.setdefault(len(txt),[]).append((wi,src,j,stage,txt,y))
    for rows in groups.values():
        for off in range(0,len(rows),64):
            batch=rows[off:off+64];pred=m(s.old.ids([r[4] for r in batch]))[:,-1].argmax(-1).tolist()
            for (wi,src,j,stage,t,y),v in zip(batch,pred):
                if stage=='f':flags[wi,src,j//4,j%4]=v==y
                else:imm[wi,src,j//4,j%4-2]=v==y
    return np.stack((imm.sum((1,2,3)),flags[...,0].all(2).sum(1),flags.all((1,2,3))),1).tolist()
def model(seed):return load_candidate(seed,'interpolated')
def occupancy(m,threshold,kind='q'):
    # Remove lexical scope for this arm. Keep the parent comparator and its signed logit.
    l=m.parent.core.blocks[0];assert len(l.sample_match._forward_hooks)==1
    l.sample_match._forward_hooks.clear()
    l.capture_gain=True;cache=[];hook=l.write.register_forward_hook(lambda mod,args,z:cache.append(z.squeeze(-1)))
    def op(k,v,q,g,mem):
        base=cache.pop();signed=l.logit_trace-base
        role=(g>0).to(g.dtype);out=[]
        for i in range(k.size(1)):
            a=k[:,i];r=q[:,i];e=((r if kind=='q' else a)[:,None]@mem).squeeze(1).norm(dim=1).detach()
            occupied=(e/(threshold+1e-7)).clamp(max=1)
            u=signed[:,i];logit=base[:,i]+u.clamp_min(0)+occupied*u.clamp_max(0)
            gain=role[:,i]*logit.sigmoid().square()
            residual=v[:,i]-(a[:,None]@mem).squeeze(1)
            mem=mem+a[:,:,None]*(gain[:,None]*residual)[:,None,:]
            out.append((r[:,None]@mem).squeeze(1))
        return torch.stack(out,1),mem
    altlayer.delta=op
    return hook
def dump(name,obj):(ROOT/name).write_text(json.dumps(obj,separators=(',',':')))
@torch.inference_mode()
def diagnostic(seed):
    torch.set_num_threads(1);m=model(seed);records=panel()
    out={k:evaluate(m,records,k) for k in ('Log','Tag','Lag','Fog','Note','Log-pad','Note-aligned','earlyNote','lateNote','bare','Entry','Memo','Cue')}
    dump(f'markers-{seed}.json',out)
    # Trace actual first-layer memory under the baseline; include all 4 assertions.
    energy={}
    for mark in ('Log','Tag','Note'):
        by=[]
        for w,n,p in records:
            rows=[(change(make_rows(w,n,p,src,'match','far')[j][0],mark),src,j) for src in (0,1) for j in (0,4)]
            t=rows[0][0];digits=[i for i,c in enumerate(t) if c.isdigit()]
            def trace(k,v,q,g,b):
                seen=[]
                for at in digits:
                    mem=native(k[:,:at],v[:,:at],q[:,:at],g[:,:at],b)[1]
                    seen.append(torch.stack([((x[:,at,None]@mem).squeeze(1)).norm(dim=-1) for x in (q,k)],-1))
                by.append(torch.stack(seen,1).tolist())
                return native(k,v,q,g,b)
            try:altlayer.delta=trace;m(s.old.ids([r[0] for r in rows]))
            finally:altlayer.delta=native
        energy[mark]=by
    dump(f'energy-{seed}.json',energy)
@torch.inference_mode()
def occupancy_grid(seed):
    torch.set_num_threads(1);records=panel()[:12];out={}
    for kind,thr in itertools.product(('k','q'),(.05,.25,1.,4.)):
        m=model(seed);h=occupancy(m,thr,kind)
        try:out[f'{kind}-{thr}']={mark:evaluate(m,records,mark) for mark in ('Log','Tag','Note')}
        finally:h.remove();altlayer.delta=native
    dump(f'occupancy-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(diagnostic,SEEDS));list(ex.map(occupancy_grid,SEEDS))
