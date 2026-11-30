import json,time,itertools
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from safetensors.torch import load_file
import exp007 as a
P=a.P; TH=(.8,.95,.99); SHA=a.SHA
@torch.no_grad()
def simulate(m,M,q,tau):
    _,l,aff,inds=a.features(m,M,q);out=l[:,:,0].argmax(-1);confidence=l[:,:,0].softmax(-1).amax(-1);n=torch.ones_like(out);done=confidence>=tau
    for k in (2,4,8):
        if k>m.nb:break
        pp=(l[:,:,:k].softmax(-1)*aff[:,:,:k].softmax(-1)[...,None]).sum(-2);v,ix=pp.max(-1);out=torch.where(done,out,ix);confidence=torch.where(done,confidence,v);n=torch.where(done,n,k);done=done|(v>=tau)
    return out,n,confidence
@torch.no_grad()
def evaluate(m):
    result={};raw={};empty={}
    for f in sorted((P/'joint_tapes').glob('*.npz')):
        d=a.b.a.load(f);y=d['y'];cy=d['cy'];data={str(t):[] for t in TH};zero=0;total=0
        for i in range(0,len(y),64):
            sl=slice(i,i+64);x,q,cx=d['x'][sl],d['q'][sl],d['cx'][sl];M=m.acquire(x);C=m.acquire(cx);zero+=int((M.reshape(len(M),m.nb,-1)==0).all(-1).sum());total+=len(M)*m.nb
            for t in TH:
                p,n,conf=simulate(m,M,q,t);p2,n2,conf2=simulate(m,C,q,t);data[str(t)].append(torch.stack([p,p2,n,n2,(conf>=t).long(),(conf2>=t).long()],1))
        result[f.stem]={};empty[f.stem]=[zero,total]
        for t,parts in data.items():
            p=torch.cat(parts);raw[f.stem+'__'+t]=p.numpy().astype(np.uint8);g=p[:,0]==y;cg=p[:,1]==cy;early=p[:,2]<m.nb;conf=p[:,4].bool()
            result[f.stem][t]=dict(n=len(y),pairs=int(g.all(-1).sum()),both_pairs=int((g.all(-1)&cg.all(-1)).sum()),answers=int(g.sum()),reads=int(p[:,2].sum()),cf_reads=int(p[:,3].sum()),early_answers=int(early.sum()),early_wrong=int((early&~g).sum()),confident_answers=int(conf.sum()),confident_wrong=int((conf&~g).sum()))
    return result,raw,empty
@torch.no_grad()
def actual(m,M,q,tau=None,fixed=None,scorer=None):
    # B=1, Q=1 for actual CPU timing: compute query prior once, append only new candidate reads.
    z=F.normalize(m.read(m.local(q.flatten(0,1))[:,-1]).reshape(1,1,64),dim=-1);aff=(m.router(z)*8).log_softmax(-1);pr=F.normalize(m.project(z),dim=-1);bank=M.reshape(1,m.nb,m.dim,16);order=aff.argsort(-1,descending=True);vs=[];ls=[];ap=[];n=0
    for k in ([fixed] if fixed else [1,2,4,8]):
        if k>m.nb:break
        idx=order[:,:,n:k];sel=bank[torch.arange(1)[:,None,None],idx];v=(pr[:,:,None,None,:]@sel).squeeze(-2);l=m.dec(v);affk=aff.gather(-1,idx);vs.append(v);ls.append(l);ap.append(affk);n=k
        ll=torch.cat(ls,-2);aa=torch.cat(ap,-1)
        if scorer is not None:
            assert fixed is not None;feat=torch.cat([z[:,:,None,:].expand(-1,-1,k,-1),v,affk[...,None],v.square().mean(-1,keepdim=True).sqrt(),sel.square().mean((-1,-2)).sqrt()[...,None]],-1);pp=scorer(feat,ll,aa)[0].exp()
        else:pp=(ll.softmax(-1)*aa.softmax(-1)[...,None]).sum(-2)
        conf,p=pp.max(-1)
        if fixed or float(conf)>=tau or k==m.nb:return p,k
    raise RuntimeError('bad cap')

@torch.no_grad()
def cost(arm,seed,m):
    d=a.b.a.load(P/'joint_tapes/familiar-s0-24.npz');x=d['x'][0:1];q=d['q'][0:1,:1];modes={'top1':lambda:m(x,q)}
    if arm in a.ARMS:
        scorers={}
        for mode in a.MODES:
            net=a.Arb();net.load_state_dict(load_file(str(P/'runs'/f'{arm}-{seed}'/f'{mode}.safetensors')));net.eval();scorers[mode]=net
        M=m.acquire(x)
        for i in range(16):
            xi,qi=d['x'][i:i+1],d['q'][i:i+1,:1];Mi=m.acquire(xi)
            for tau in TH:
                p,n,_=simulate(m,Mi,qi,tau);p2,n2=actual(m,Mi,qi,tau=tau);assert torch.equal(p,p2) and int(n)==n2
            for mode,k in [('top2',2),('all',m.nb)]:
                f,l,aff,_=a.features(m,Mi,qi,mode);p=scorers[mode](f,l,aff)[0].argmax(-1);p2,_=actual(m,Mi,qi,fixed=k,scorer=scorers[mode]);assert torch.equal(p,p2)
        modes.update({'fixed_top2':lambda:actual(m,m.acquire(x),q,fixed=2),'fixed_all':lambda:actual(m,m.acquire(x),q,fixed=m.nb),'learned_top2':lambda:actual(m,m.acquire(x),q,fixed=2,scorer=scorers['top2']),'learned_all':lambda:actual(m,m.acquire(x),q,fixed=m.nb,scorer=scorers['all']),'adaptive95':lambda:actual(m,m.acquire(x),q,tau=.95)})
    for v in modes.values():
        for _ in range(3):v()
    times={k:[] for k in modes}
    for r in range(30):
        keys=list(modes);keys=keys[r%len(keys):]+keys[:r%len(keys)]
        for k in keys:
            start=time.process_time_ns();modes[k]();times[k].append((time.process_time_ns()-start)/1e6)
    return {k:dict(median_ms=float(np.median(v)),raw_ms=v) for k,v in times.items()}
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);out=P/'adaptive_runs';out.mkdir();results={};costs={}
    for arm,seed in itertools.product((*a.ARMS,'delta','attention'),a.SEEDS):
        m=a.parent(arm,seed);name=f'{arm}-{seed}'
        if arm in a.ARMS:
            r,raw,e=evaluate(m);np.savez_compressed(out/f'{name}.npz',**raw);results[name]={'metrics':r,'zero_banks':e}
        costs[name]=cost(arm,seed,m);print(name,flush=True)
    (P/'ADAPTIVE.json').write_text(json.dumps(results,indent=2));(P/'COST.json').write_text(json.dumps(costs,indent=2))
