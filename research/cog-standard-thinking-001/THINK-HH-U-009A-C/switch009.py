import sys,itertools,json
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import run009 as a
P=a.P;SHA=a.SHA;MODES=('strength','trace','combined');STEPS=256;B=64

def prep():
    seen,n,_=a.prior()
    for folder in ('tapes','challenge_tapes'):
        for p in (P/folder).glob('*.npz'):
            with np.load(p) as z:
                for k in ('x','cx'):seen.update(a.canon(x) for x in z[k]);n+=len(z[k])
    prev=len(seen);t=P/'switch_tapes';t.mkdir();r=np.random.default_rng(992026);counts={}
    for dom,s,load in [('held',0,8),('held',1,8),('held',2,8),('held',0,16),('familiar',0,24)]:
        d=a.generate(r,load,256,dom=='held',s,seen);name=f'{dom}-s{s}-{load}';np.savez_compressed(t/f'{name}.npz',**d);counts[name]=len(d['x'])
    assert len(seen)-prev==2*sum(counts.values());lock={'source':{n:SHA(P/n) for n in ('switch009.py','SWITCH_PROTOCOL.md','run009.py','LOCK.json','CHALLENGE_LOCK.json')},'tapes':{p.name:SHA(p) for p in t.glob('*.npz')},'prior_unique_tables':prev,'prior_rows':n,'new_tables':len(seen)-prev,'counts':counts};(P/'SWITCH_LOCK.json').write_text(json.dumps(lock,indent=2));print('SWITCH PREPARED',lock['new_tables'],flush=True)

@torch.no_grad()
def cache(m,d):
    ds=[];err=0.;max_fixed_err=0.
    for j in range(0,len(d['x']),64):
        sl=slice(j,j+64);x=torch.as_tensor(d['x'][sl],dtype=torch.long);pos=torch.as_tensor(d['isolated'][sl][:,[0,2]],dtype=torch.long);owners=torch.as_tensor(d['event_owner'][sl],dtype=torch.long);N,T=x.shape;K=m.nb;D=m.dim;E=owners.size(1);L=T//E
        q=torch.as_tensor(d['q'][sl],dtype=torch.long).clone();who=owners.gather(1,pos);q[:,:,1]=97+who//8;q[:,:,2]=97+who%8
        h=m.local(x);k,v,g,route=m.factors(x);k=k.reshape(N,T,K,D);g=g.squeeze(-1);z=F.normalize(m.read(m.local(q.flatten(0,1))[:,-1]).reshape(N,2,64),dim=-1);aff=(m.router(z)*8).log_softmax(-1);pr=F.normalize(m.project(z),dim=-1)
        # Fix one source bank independent of either question.
        mass=(route*g[...,None]).reshape(N,E,L,K).sum(2);best=mass.gather(1,pos[...,None].expand(-1,-1,K)).argmax(-1)
        adj=pr[:,:,None,:].expand(-1,-1,K,-1).clone();coef=[]
        for t in reversed(range(T)):
            kt=k[:,t,None];a0=(adj*kt).sum(-1)*g[:,t,None,None];coef.append(a0);adj=adj-a0[...,None]*kt
        c=torch.stack(coef[::-1],-1);c2=c.reshape(N,2,K,E,L);rc=torch.einsum('bqket,betv->bqkev',c2,v.reshape(N,E,L,16));r=rc.sum(-2);direct=torch.einsum('bqd,bkdm->bqkm',pr,m.acquire(x).reshape(N,K,D,16));e=(r-direct).abs().max().item();err=max(err,e);assert e<3e-5
        tt=torch.arange(T,dtype=h.dtype)/128;clock=torch.stack([torch.ones_like(tt),tt,tt.square()],-1).expand(N,-1,-1);hv=torch.cat([h,clock],-1);tags=torch.einsum('bqket,betv->bqkev',c2,hv.reshape(N,E,L,99));trace=tags.sum(-2);w=(trace*aff.exp()[...,None]).sum(-2)
        iv=rc[torch.arange(N)[:,None,None],torch.arange(2)[None,:,None],best[:,None,:],pos[:,None,:]];it=tags[torch.arange(N)[:,None,None],torch.arange(2)[None,:,None],best[:,None,:],pos[:,None,:]];ia=aff.gather(-1,best[:,None,:].expand(-1,2,-1));base,t,ww,logit=a.pack(m,iv,it,z,ia,w)
        # Explicit fixed-source-matrix parity on first 4 worlds of each batch.
        n0=min(4,N);ks=k[:n0].reshape(n0,T,64);vv=v[:n0];gg=g[:n0];event=torch.arange(T)//L
        for source in (0,1):
            vals=vv*(event[None,:]==pos[:n0,source,None])[...,None];M=torch.zeros(n0,64,16)
            for kk,yy,ggg in zip(ks.split(32,1),vals.split(32,1),gg[...,None].split(32,1)):
                mat=(ggg*(kk@kk.transpose(-1,-2))).tril(-1);u=torch.linalg.solve_triangular(mat,ggg*(yy-kk@M),upper=False,unitriangular=True);M=M+kk.transpose(-1,-2)@u
            bank=M.reshape(n0,K,D,16)[torch.arange(n0),best[:n0,source]];rr=pr[:n0]@bank;max_fixed_err=max(max_fixed_err,float((rr-iv[:n0,:,source]).abs().max()));assert max_fixed_err<3e-5
        ds.append(dict(base=base,tag=t,witness=ww,pred=logit.argmax(-1),order=pos,answer=torch.as_tensor(d['y'][sl,0],dtype=torch.long),bank=best))
    return a.cat(ds),err,max_fixed_err

class Switch(a.Verifier):
    def forward(self,base,tag,witness,mode):
        # No candidate value, decoded probabilities, or correctness labels.
        if mode=='trace':base=torch.cat([base[...,:64],base[...,64:]*0],-1)
        else:base=torch.cat([base[...,:64],base[...,64:80]*0,base[...,80:81],base[...,81:84]*0,base[...,84:85]],-1)
        t=self.project(tag);w=self.project(witness);t=torch.cat([F.normalize(t[...,:5],dim=-1,eps=1e-7),F.normalize(t[...,5:],dim=-1,eps=1e-7)],-1);w=torch.cat([F.normalize(w[...,:5],dim=-1,eps=1e-7),F.normalize(w[...,5:],dim=-1,eps=1e-7)],-1)
        if mode=='strength':t=t*0;w=w*0
        return self.net(torch.cat([base,t,w],-1)).squeeze(-1)
def score(s,d):
    # score shape N, 2 questions, 2 sources
    ok=torch.stack([s[:,0,0]>s[:,0,1],s[:,1,1]>s[:,1,0]],1);both=ok.all(1);later=d['order'][:,1]>d['order'][:,0];equal=(d['pred']==d['answer'][:,None,None]).all((1,2));return dict(n=len(s),pairs=int(both.sum()),queries=int(ok.sum()),ties=int((s[...,0]==s[...,1]).sum()),later_n=int(later.sum()),later_pairs=int((later&both).sum()),earlier_n=int((~later).sum()),earlier_pairs=int((~later&both).sum()),all_predictions_same_correct_n=int(equal.sum()),all_predictions_same_correct_pairs=int((equal&both).sum()))
def fit(job):
    arm,seed=job;torch.set_num_threads(1);m=a.parent(arm,seed);out=P/'switch_runs'/f'{arm}-{seed}';out.mkdir(parents=True,exist_ok=False);tr=[];ev={};err=0.;fixed=0.
    for f in sorted((P/'tapes').glob('train*.npz')):
        d,e,e2=cache(m,dict(np.load(f)));tr.append(d);err=max(err,e);fixed=max(fixed,e2)
    tr=a.cat(tr)
    for f in sorted((P/'switch_tapes').glob('*.npz')):
        d,e,e2=cache(m,dict(np.load(f)));ev[f.stem]=d;err=max(err,e);fixed=max(fixed,e2)
    result={};saved={}
    for mode in MODES:
        torch.manual_seed(seed+9920);model=Switch();opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01);rng=torch.Generator().manual_seed(seed+9921);log=[]
        for j in range(STEPS):
            idx=torch.randint(len(tr['base']),(B,),generator=rng);s=model(**{k:tr[k][idx] for k in ('base','tag','witness')},mode=mode);loss=F.cross_entropy(s.flatten(0,1),torch.arange(2).repeat(B));opt.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(model.parameters(),1);assert torch.isfinite(gn);opt.step()
            if (j+1)%64==0:log.append(float(loss.detach()))
        save_file(model.state_dict(),str(out/f'{mode}.safetensors'));torch.save({'opt':opt.state_dict(),'rng':rng.get_state(),'step':STEPS},out/f'{mode}.pt');model.load_state_dict(load_file(str(out/f'{mode}.safetensors')),strict=True);model.eval();panels={};permerr=0.;permc=0
        with torch.no_grad():
            for name,d in ev.items():
                feat={k:d[k] for k in ('base','tag','witness')};s=model(**feat,mode=mode);swap=model(**{k:v.flip(2) for k,v in feat.items()},mode=mode).flip(2);permerr=max(permerr,float((s-swap).abs().max()));assert permerr<=1e-4;permc+=int(((s[...,0]>s[...,1])!=(swap[...,0]>swap[...,1])).sum());fixed_query=s[:,:1].expand_as(s);raw_query_sham={**feat,'base':torch.cat([feat['base'][...,:64].flip(1),feat['base'][...,64:]],-1)};ref_sham={**feat,'witness':feat['witness'].roll(1,0)};sh=model(**raw_query_sham,mode=mode);rh=model(**ref_sham,mode=mode);mm=score(s,d);mm['fixed_query_pairs']=score(fixed_query,d)['pairs'];mm['explicit_query_swap_pairs']=score(sh,d)['pairs'];mm['reference_shuffle_pairs']=score(rh,d)['pairs'];mm['norm_pairs']=score(d['base'][...,84],d)['pairs'];mm['affinity_pairs']=score(d['base'][...,80],d)['pairs'];panels[name]=mm
                for k,v in [('score',s),('query_swap',sh),('reference_shuffle',rh),('norm',d['base'][...,84]),('affinity',d['base'][...,80]),('pred',d['pred']),('bank',d['bank'])]:saved[f'{mode}__{name}__{k}']=v.numpy()
        result[mode]=dict(params=sum(p.numel() for p in model.parameters()),log=log,sha=SHA(out/f'{mode}.safetensors'),resume_sha=SHA(out/f'{mode}.pt'),permutation_error=permerr,permutation_changes=permc,panels=panels);print('SWITCH',arm,seed,mode,panels['held-s0-8'],flush=True)
    np.savez_compressed(out/'predictions.npz',**saved);(out/'result.json').write_text(json.dumps(dict(arm=arm,seed=seed,steps=STEPS,query_targets=STEPS*B*2,max_adjoint_error=err,max_fixed_matrix_error=fixed,modes=result),indent=2))
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if sys.argv[1]=='prep':prep()
    else:
        lock=json.loads((P/'SWITCH_LOCK.json').read_text());assert all(SHA(P/k)==v for k,v in lock['source'].items());assert all(SHA(P/'switch_tapes'/k)==v for k,v in lock['tapes'].items());from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(3) as ex:list(ex.map(fit,itertools.product(a.ARMS,a.SEEDS)))
