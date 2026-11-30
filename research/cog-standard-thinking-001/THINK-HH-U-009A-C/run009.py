import sys, json, hashlib, time, itertools, re, zipfile
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import bank006 as b
import audit005 as au
P=Path(__file__).resolve().parent; ROOT=P.parent; OLD=Path('/mnt/data/think007/work'); PRE8=ROOT/'inherited008'; SEEDS=(5101,5107,5113); ARMS=('b4','b8bal'); MODES=('correct','prov','clock','tag','tag_correct'); STEPS=256; B=64
SHA=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canon(x):return tuple(sorted(dict(au.parse(x)).items()))
def inherited():
    # archive bytes, not only working files
    records={}
    for fn in ('COG_THINK_HH_U_005A_F_EVIDENCE.zip','COG_THINK_HH_U_006A_B_EVIDENCE.zip','COG_THINK_HH_U_007A_C_EVIDENCE.zip'):
        p=P.parents[1]/fn
        with zipfile.ZipFile(p) as z:
            name=next(n for n in z.namelist() if n.endswith('SHA256SUMS.json')); d=json.loads(z.read(name)); print(fn,'manifest',len(d),flush=True)
            for k,v in d.items():assert hashlib.sha256(z.read(k)).hexdigest()==v,(fn,k)
            records[fn]={'sha256':SHA(p),'members_verified':len(d)}
    d=json.loads((PRE8/'SHA256SUMS.json').read_text());assert all(SHA(PRE8/k)==v for k,v in d.items());records['008D']={'sha256':SHA(ROOT/'COG_THINK_HH_U_008D_VALIDITY_DIAGNOSTIC.zip'),'members_verified':len(d)}
    return records

def prior():
    dirs=[]
    for root,names in [(Path('/mnt/data/think005/work'),['tapes','extend_tapes','refine_tapes','invariance_tapes','confirm_tapes']),(Path('/mnt/data/think006/work'),['tapes','gate_tapes','gate_tapes_partial']),(OLD,['tapes','joint_tapes']),(PRE8,['tapes'])]:dirs.extend(root/n for n in names)
    seen=set();n=0; files={}
    for d in dirs:
        for p in sorted(d.glob('*.npz')):
            with np.load(p,allow_pickle=False) as z:
                for k in ('x','cx','ax'):
                    if k in z:
                        seen.update(canon(x) for x in z[k]);n+=len(z[k]);files[str(p)]=SHA(p)
    return seen,n,files

def generate(rng,load,n,held,s,seen):
    pool=np.array([i for i in range(64) if ((i//8+i%8)%4==0)==held]);data={k:[] for k in ('x','cx','q','y','cy','event_owner','event_value','latest','isolated')}
    def name(k):return chr(97+k//8)+chr(97+k%8)
    def record(k,v):return name(k)+chr(v+65)+';' if s==0 else name(k)+'='+chr(v+65)+'!' if s==1 else name(k)+'/'+chr(v+65)+'.'
    def query(k):return '?'+name(k)+':' if s==0 else '#'+name(k)+'=' if s==1 else '['+name(k)+']'
    attempts=0
    while len(data['x'])<n:
        attempts+=1
        if attempts>n*200:raise RuntimeError('generation exhausted')
        ids=rng.choice(pool,load,replace=False);v=rng.integers(8,size=load);v[1]=v[0];v[2]=(v[0]+rng.integers(1,8))%8
        a,wrong,other=map(int,ids[:3]);old=int(v[0]);mid=int((old+rng.integers(1,8))%8);new=int((old+rng.integers(1,8))%8)
        tpos=sorted(rng.choice(load+2,3,replace=False).tolist()); rest=list(zip(ids[1:].tolist(),v[1:].tolist()));rng.shuffle(rest); rec=[];j=0
        for i in range(load+2):
            if i in tpos:rec.append((a,mid if i==tpos[1] else old))
            else:rec.append(rest[j]);j+=1
        cf=rec.copy();cf[tpos[-1]]=(a,new)
        x=np.frombuffer(''.join(record(k,v) for k,v in rec).encode(),dtype=np.uint8).copy();cx=np.frombuffer(''.join(record(k,v) for k,v in cf).encode(),dtype=np.uint8).copy();w,cw=canon(x),canon(cx)
        if w in seen or cw in seen or w==cw:continue
        seen.update([w,cw]);q=np.array([list(query(k).encode()) for k in (a,other)],np.uint8);y=np.array([old,v[2]],np.uint8)+65;cy=np.array([new,v[2]],np.uint8)+65
        assert np.array_equal(au.labels(au.parse(x),q)[0],y) and np.array_equal(au.labels(au.parse(cx),q)[0],cy)
        oi=[k for k,_ in rec].index(other);wi=[k for k,_ in rec].index(wrong)
        for k,val in dict(x=x,cx=cx,q=q,y=y,cy=cy,event_owner=[k for k,v in rec],event_value=[v for k,v in rec],latest=[tpos[-1],oi],isolated=[tpos[-1],tpos[0],wi]).items():data[k].append(val)
    return {k:np.array(v,dtype=np.uint8) for k,v in data.items()}

def prep():
    rec=inherited();seen,n,files=prior();before=len(seen);print('prior',n,before,len(files),flush=True);(P/'tapes').mkdir(exist_ok=False);rng=np.random.default_rng(990026);counts={}
    for split,held,s,nload,nworld in [('train',False,s,l,384) for s in (0,1) for l in (4,8,12)]+[('held',True,s,l,256) for s in (0,1) for l in (8,16)]+[('held',True,2,8,256)]+[('familiar',False,s,24,256) for s in (0,1)]:
        d=generate(rng,nload,nworld,held,s,seen);name=f'{split}-s{s}-{nload}';np.savez_compressed(P/'tapes'/f'{name}.npz',**d);counts[name]=nworld
    parents={}
    for arm,seed in itertools.product(ARMS,SEEDS):
        f=OLD/'joint_runs'/f'{arm}-{seed}-s0-c0'/'weights.safetensors';d=json.loads((f.parent/'result.json').read_text());assert SHA(f)==d['sha']==json.loads((PRE8/'LOCK.json').read_text())['parents'][f'{arm}-{seed}'];parents[f'{arm}-{seed}']=d['sha']
    assert len(seen)-before==2*sum(counts.values()); (P/'SPLIT.json').write_text(json.dumps(dict(prior_inputs=n,prior_unique=before,prior_files=len(files),new_tables=len(seen)-before,counts=counts,overlap=0),indent=2));(P/'LOCK.json').write_text(json.dumps(dict(source={f.name:SHA(f) for f in [P/'run009.py',P/'PROTOCOL.md',P/'run.py',P/'extend.py',P/'bank006.py',P/'audit005.py',P/'refine.py']},tapes={f.name:SHA(f) for f in (P/'tapes').glob('*')},parents=parents,inherited=rec,prior_files=files),indent=2));print('prep complete',len(seen)-before,flush=True)

def parent(arm,seed):
    m=b.Bank(arm);f=OLD/'joint_runs'/f'{arm}-{seed}-s0-c0'/'weights.safetensors';assert SHA(f)==json.loads((P/'LOCK.json').read_text())['parents'][f'{arm}-{seed}'];m.load_state_dict(load_file(str(f)),strict=True);return m.eval().requires_grad_(False)

def read_features(m,x,q,latest,isolated,events):
    # bank-specific adjoint of exact fixed key/gain linear delta update.
    N,T=x.shape;Q=q.size(1);K=m.nb;D=m.dim;E=events.size(1);L=T//E;assert T==E*L
    h=m.local(x);k,v,g,_=m.factors(x);k=k.reshape(N,T,K,D);g=g.squeeze(-1)
    z=F.normalize(m.read(m.local(q.flatten(0,1))[:,-1]).reshape(N,Q,64),dim=-1);aff=(m.router(z)*8).log_softmax(-1);pr=F.normalize(m.project(z),dim=-1);adj=pr[:,:,None,:].expand(-1,-1,K,-1).clone();coef=[]
    for t in reversed(range(T)):
        kt=k[:,t,None];a=(adj*kt).sum(-1)*g[:,t,None,None];coef.append(a);adj=adj-a[...,None]*kt
    c=torch.stack(coef[::-1],-1);c2=c.reshape(N,Q,K,E,L);rc=torch.einsum('bqket,betv->bqkev',c2,v.reshape(N,E,L,16));r=rc.sum(-2)
    ref=torch.einsum('bqd,bkdm->bqkm',pr,m.acquire(x).reshape(N,K,D,16));err=(r-ref).abs().max().item();assert err<3e-5,err
    # Full 96-D contraction only offline; compact learned linear tag stored online.
    tt=torch.arange(T,dtype=h.dtype)/128;clock=torch.stack([torch.ones_like(tt),tt,tt.square()],-1).expand(N,-1,-1);hv=torch.cat((h,clock),-1);tags=torch.einsum('bqket,betv->bqkev',c2,hv.reshape(N,E,L,99));trace=tags.sum(-2);norm=rc.norm(dim=-1);idx=latest[:,:,None,None].expand(-1,-1,K,1);cur=norm.gather(-1,idx).squeeze(-1);dom=(cur>norm.sum(-1)*.5)&(cur>1e-6);frac=cur/norm.sum(-1).clamp_min(1e-6)
    # same reference across candidates, derived from the authentic full snapshot
    witness=(trace*aff.exp()[...,None]).sum(-2)
    # deterministic isolated event construction for target question only
    ix=isolated[:,None,:,None].expand(-1,K,-1,16);iso=rc[:,0].gather(2,ix);itags=tags[:,0].gather(2,isolated[:,None,:,None].expand(-1,K,-1,99));best=iso.norm(dim=-1).argmax(1);idxb=best[:,None,:,None];iv=iso.gather(1,idxb.expand(-1,1,-1,16)).squeeze(1);it=itags.gather(1,idxb.expand(-1,1,-1,99)).squeeze(1);ia=aff[:,0].gather(-1,best)
    return r,trace,z,aff,witness,dom,frac,iv,it,ia,err

def pack(m,r,t,z,aff,witness):
    logits=m.dec(r);p=logits.softmax(-1);top=p.topk(2,dim=-1).values;entropy=-(p*p.clamp_min(1e-10).log()).sum(-1);conf=torch.stack([aff,top[...,0],top[...,0]-top[...,1],entropy,r.norm(dim=-1)],-1)
    base=torch.cat([z[...,None,:].expand(*r.shape[:-1],64),r,conf],-1);w=witness[...,None,:].expand_as(t)
    return base,t,w,logits

@torch.no_grad()
def cache_panel(m,d,cf=False):
    real={k:[] for k in ('base','tag','witness','logits','prov','frac','y')};iso={k:[] for k in ('base','tag','witness','logits','prov','y')};maxerr=0.
    for j in range(0,len(d['x']),64):
        sl=slice(j,j+64);x,q,latest,isolated,events=[torch.tensor(d[k][sl],dtype=torch.long) for k in ('cx' if cf else 'x','q','latest','isolated','event_owner')];y=torch.tensor(d['cy' if cf else 'y'][sl],dtype=torch.long)
        r,t,z,aff,w,dom,frac,iv,it,ia,err=read_features(m,x,q,latest,isolated,events);maxerr=max(maxerr,err);realpack=pack(m,r,t,z,aff,w);isopack=pack(m,iv,it,z[:,0],ia,w[:,0]);ip=torch.zeros(len(x),3,dtype=torch.bool);ip[:,0]=True
        for k,v in zip(real,(*realpack,dom,frac,y)):real[k].append(v)
        for k,v in zip(iso,(*isopack,ip,y[:,0])):iso[k].append(v)
    return {k:torch.cat(v) for k,v in real.items()},{k:torch.cat(v) for k,v in iso.items()},maxerr

class Verifier(nn.Module):
    def __init__(self):
        super().__init__();self.proj=nn.Linear(96,5,bias=False);self.net=nn.Sequential(nn.Linear(85+16,64),nn.GELU(),nn.Linear(64,1));nn.init.normal_(self.proj.weight,std=.05)
    def project(self,t):return torch.cat([self.proj(t[...,:96]),t[...,96:]],-1)
    def forward(self,base,tag,witness,mode):
        t=self.project(tag);w=self.project(witness)
        if mode in ('correct','prov'):t=t*0;w=w*0
        elif mode=='clock':t=torch.cat([t[...,:5]*0,t[...,5:]],-1);w=torch.cat([w[...,:5]*0,w[...,5:]],-1)
        return self.net(torch.cat([base,t,w],-1)).squeeze(-1)

def flatten(d):return {k:v.flatten(0,1) for k,v in d.items()}
def cat(ds):return {k:torch.cat([d[k] for d in ds],0) for k in ds[0]}
def get_logits(model,d,mode):return model(d['base'],d['tag'],d['witness'],mode)
def loss(model,d,mode):
    s=get_logits(model,d,mode);lab=d['logits'].argmax(-1)==d['y'][...,None] if 'correct' in mode else d['prov'];return F.binary_cross_entropy_with_logits(s,lab.float())
def score(model,real,iso,mode):
    s=get_logits(model,real,mode);si=get_logits(model,iso,mode);aff=real['base'][...,80];lp=(aff+F.logsigmoid(s)).softmax(-1);pred=(real['logits'].softmax(-1)*lp[...,None]).sum(-2).argmax(-1);p0=real['logits'].argmax(-1).gather(-1,aff.argmax(-1,keepdim=True)).squeeze(-1);fixed=(real['logits'].softmax(-1)*aff.softmax(-1)[...,None]).sum(-2).argmax(-1)
    return dict(pred=pred,p0=p0,fixed=fixed,score=s.sigmoid(),iso_score=si.sigmoid(),prov=real['prov'],frac=real['frac'],iso_pred=iso['logits'].argmax(-1),bank_pred=real['logits'].argmax(-1))

def metrics(r,y,cy=None):
    z=r['pred']==y;pred=r['score']>=.5;lab=r['prov'];out=dict(n=len(y),pairs=int(z.all(-1).sum()),answers=int(z.sum()),tp=int((pred&lab).sum()),fp=int((pred&~lab).sum()),fn=int((~pred&lab).sum()),tn=int((~pred&~lab).sum()),top_prov=int(lab.gather(-1,r['score'].argmax(-1,keepdim=True)).sum()),has_prov=int(lab.any(-1).sum()),p0_pairs=int((r['p0']==y).all(-1).sum()),fixed_pairs=int((r['fixed']==y).all(-1).sum()))
    si=r['iso_score'];ip=r['iso_pred'];label=y[:,0];out['iso_all_correct']=int(((si[:,0]>si[:,1])&(si[:,0]>si[:,2])).sum());out['iso_current_answer_correct']=int((ip[:,0]==label).sum())
    for j,kind in [(1,'stale'),(2,'wrong_owner')]:
        win=si[:,0]>si[:,j];matched=(ip[:,0]==label)&(ip[:,j]==label);out[kind+'_wins']=int(win.sum());out[kind+'_matched_n']=int(matched.sum());out[kind+'_matched_wins']=int((win&matched).sum())
    return out

def fit(job):
    arm,seed=job;torch.set_num_threads(1);m=parent(arm,seed);out=P/'runs'/f'{arm}-{seed}';out.mkdir(parents=True,exist_ok=False);train=[];isotrain=[];ev={};err=0.
    for f in sorted((P/'tapes').glob('*.npz')):
        d=dict(np.load(f));r,i,e=cache_panel(m,d);err=max(err,e)
        if f.stem.startswith('train'):train.append(flatten(r));isotrain.append(i)
        else:rc,ic,e=cache_panel(m,d,True);err=max(err,e);ev[f.stem]=(r,i,rc,ic)
    train=cat(train);isotrain=cat(isotrain);res={};saved={};t0=time.perf_counter()
    for mode in MODES:
        torch.manual_seed(seed+9900);model=Verifier();opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01);rng=torch.Generator().manual_seed(seed+992);log=[]
        for step in range(STEPS):
            a=torch.randint(len(train['y']),(B,),generator=rng);c=torch.randint(len(isotrain['y']),(B,),generator=rng);l=.5*(loss(model,{k:v[a] for k,v in train.items()},mode)+loss(model,{k:v[c] for k,v in isotrain.items()},mode));opt.zero_grad();l.backward();gn=nn.utils.clip_grad_norm_(model.parameters(),1);assert torch.isfinite(gn);opt.step()
            if (step+1)%64==0:log.append(float(l.detach()))
        save_file(model.state_dict(),str(out/f'{mode}.safetensors'));torch.save({'opt':opt.state_dict(),'rng':rng.get_state(),'step':STEPS},out/f'{mode}.pt');model.load_state_dict(load_file(str(out/f'{mode}.safetensors')),strict=True);model.eval();res[mode]=dict(log=log,params=sum(p.numel() for p in model.parameters()),checkpoint_sha=SHA(out/f'{mode}.safetensors'),resume_sha=SHA(out/f'{mode}.pt'),panels={})
        with torch.no_grad():
            for name,(r,i,rc,ic) in ev.items():
                a=score(model,r,i,mode);c=score(model,rc,ic,mode);mr=metrics(a,r['y']);mc=metrics(c,rc['y']);mr['cf_pairs']=mc['pairs'];mr['both_pairs']=int(((a['pred']==r['y']).all(-1)&(c['pred']==rc['y']).all(-1)).sum());res[mode]['panels'][name]=mr
                for tag,vals in [('orig',a),('cf',c)]:
                    for k,v in vals.items():saved[f'{mode}__{name}__{tag}__{k}']=v.numpy()
        print('DONE',arm,seed,mode,res[mode]['panels']['held-s0-8'],flush=True)
    np.savez_compressed(out/'predictions.npz',**saved);(out/'result.json').write_text(json.dumps(dict(arm=arm,seed=seed,max_adjoint_error=err,steps=STEPS,world_group_presentations=STEPS*B*2,seconds=time.perf_counter()-t0,modes=res),indent=2))
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if sys.argv[1]=='prep':prep()
    else:
        lock=json.loads((P/'LOCK.json').read_text());assert all(SHA(P/k)==v for k,v in lock['source'].items());assert all(SHA(P/'tapes'/k)==v for k,v in lock['tapes'].items());from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(3) as pool:list(pool.map(fit,itertools.product(ARMS,SEEDS)))
