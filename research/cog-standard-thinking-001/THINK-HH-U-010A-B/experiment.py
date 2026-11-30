import os,sys,json,hashlib,time,itertools,shutil,zipfile
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import bank006 as b
import audit005 as au
P=Path(__file__).resolve().parent; OLD=Path('/mnt/data/think009/work'); SEEDS=(5101,5107,5113); ARMS=('delta','b4'); MODES=('base','wide','joint'); STEPS=384; B=32
SHA=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
SCHED=[f'train-s{s}-{n}' for s in (0,1) for n in (4,8,12,16)]
EVAL=[f'held-s{s}-{n}' for s in (0,1) for n in (8,16)]+['held-s2-8','familiar-s0-24','familiar-s1-24']
def canonical(x):return tuple(sorted(dict(au.parse(x)).items()))
def gen(rng,n,s,held,count,seen):
    pool=np.array([i for i in range(64) if ((i//8+i%8)%4==0)==held]); out={k:[] for k in ('x','cx','q','y','cy','latest','owners','same')}
    def name(k):return chr(97+k//8)+chr(97+k%8)
    def rec(k,v):return name(k)+(chr(v+65)+';' if s==0 else '='+chr(v+65)+'!' if s==1 else '/'+chr(v+65)+'.')
    def qry(k):return ('?' if s==0 else '#' if s==1 else '[')+name(k)+(':' if s==0 else '=' if s==1 else ']')
    while len(out['x'])<count:
        ids=rng.choice(pool,n,replace=False); vals=rng.integers(8,size=n); same=len(out['x'])%2==0; vals[1]=vals[0];vals[2]=vals[0] if same else (vals[0]+rng.integers(1,8))%8
        a,other=int(ids[0]),int(ids[2]); old=int(vals[0]); mid=int((old+rng.integers(1,8))%8); new=int((old+rng.integers(1,8))%8); pos=sorted(rng.choice(n+2,3,replace=False));rest=list(zip(ids[1:].tolist(),vals[1:].tolist()));rng.shuffle(rest); rs=[];j=0
        for i in range(n+2):
            if i in pos:rs.append((a,mid if i==pos[1] else old))
            else:rs.append(rest[j]);j+=1
        cf=rs.copy();cf[pos[-1]]=(a,new);x=np.frombuffer(''.join(rec(k,v) for k,v in rs).encode(),np.uint8).copy();cx=np.frombuffer(''.join(rec(k,v) for k,v in cf).encode(),np.uint8).copy();c,cc=canonical(x),canonical(cx)
        if c in seen or cc in seen or c==cc:continue
        seen.update((c,cc));q=np.array([list(qry(k).encode()) for k in (a,other)],np.uint8);y=np.array([old,vals[2]],np.uint8)+65;cy=np.array([new,vals[2]],np.uint8)+65;latest=[pos[-1],[k for k,v in rs].index(other)];assert np.array_equal(au.labels(au.parse(x),q)[0],y) and np.array_equal(au.labels(au.parse(cx),q)[0],cy)
        for k,v in dict(x=x,cx=cx,q=q,y=y,cy=cy,latest=latest,owners=[k for k,v in rs],same=same).items():out[k].append(v)
    return {k:np.asarray(v,dtype=np.uint8) for k,v in out.items()}
def prep():
    # Verify inherited archive prior to use.
    archive=P.parents[1]/'COG_THINK_HH_U_009A_C_EVIDENCE.zip';z=zipfile.ZipFile(archive);name='SHA256SUMS.json';d=json.loads(z.read(name));assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in d.items());print('archive checked',len(d),flush=True)
    lock=json.loads((OLD/'LOCK.json').read_text()); seen=set();n=0;paths=list(lock['prior_files'])+list(str(p) for folder in ('tapes','challenge_tapes','switch_tapes') for p in (OLD/folder).glob('*.npz')); paths=sorted(set(paths))
    for path in paths:
        with np.load(path,allow_pickle=False) as t:
            for k in ('x','cx','ax'):
                if k in t:seen.update(canonical(x) for x in t[k]);n+=len(t[k])
    before=len(seen);print('prior',n,len(paths),before,flush=True);(P/'tapes').mkdir();rng=np.random.default_rng(10102026)
    for panel in SCHED+EVAL:
        split,ss,load=panel.split('-');d=gen(rng,int(load),int(ss[1]),split=='held',512 if split=='train' else 256,seen);np.savez_compressed(P/'tapes'/f'{panel}.npz',**d)
    (P/'parents').mkdir();parents={};prev=json.loads((OLD/'PARENT_RECEIPTS.json').read_text())
    for arm,seed in itertools.product((*ARMS,'attention'),SEEDS):
        f=OLD/'parents'/f'{arm}-{seed}'/'weights.safetensors';assert SHA(f)==prev[f'{arm}-{seed}'];dst=P/'parents'/f'{arm}-{seed}.safetensors';shutil.copyfile(f,dst);parents[dst.name]=SHA(dst)
    assert len(seen)-before==2*(len(SCHED)*512+len(EVAL)*256)
    (P/'SPLIT.json').write_text(json.dumps(dict(prior_rows=n,prior_files=len(paths),prior_unique=before,new_tables=len(seen)-before,train_worlds=len(SCHED)*512,eval_worlds=len(EVAL)*256,overlap=0,inherited_manifest_checks=len(json.loads(z.read(name)))),indent=2))
    files=[*P.glob('*.py'),P/'PROTOCOL.md',P/'SPLIT.json',*sorted((P/'parents').glob('*')),*sorted((P/'tapes').glob('*'))];(P/'LOCK.json').write_text(json.dumps({str(f.relative_to(P)):SHA(f) for f in files},indent=2));print('PREPARED',flush=True)
class Model(nn.Module):
    def __init__(self,arm,mode,seed):
        super().__init__();self.m=b.Bank(arm);self.m.load_state_dict(load_file(str(P/'parents'/f'{arm}-{seed}.safetensors')),strict=True);self.mode=mode;self.K=self.m.nb;self.D=self.m.dim;self.V=16 if mode=='base' else 24
        if self.V==24:
            self.tag=nn.Linear(96,8);self.time=nn.Linear(1,8,bias=False);self.extra=nn.Linear(8,256,bias=False);nn.init.zeros_(self.extra.weight);self.ident=nn.Linear(8,16);self.version=nn.Linear(8,1);self.scorer=nn.Sequential(nn.Linear(64+24,48),nn.GELU(),nn.Linear(48,1));nn.init.zeros_(self.scorer[-1].weight);nn.init.zeros_(self.scorer[-1].bias)
    def acquire(self,x):
        h=self.m.local(x);raw,v,g=self.m.write(h).split([64,16,1],-1);k,_=self.m.keys(raw);v=v.tanh();g=g.sigmoid()
        if self.V==24:
            t=torch.arange(x.shape[1],device=x.device,dtype=h.dtype)[None,:,None].expand(len(x),-1,-1)/128;v=torch.cat((v,(self.tag(h)+self.time(t)).tanh()),-1)
        M=x.new_zeros((len(x),64,self.V),dtype=v.dtype)
        for kk,vv,gg in zip(k.split(32,1),v.split(32,1),g.split(32,1)):
            sys=(gg*(kk@kk.transpose(-1,-2))).tril(-1);u=torch.linalg.solve_triangular(sys,gg*(vv-kk@M),upper=False,unitriangular=True);M=M+kk.transpose(-1,-2)@u
        return M,(k,v,g)
    def retrieve(self,M,q):
        z=F.normalize(self.m.read(self.m.local(q.flatten(0,1))[:,-1]).reshape(len(q),q.shape[1],64),dim=-1)
        if self.K==1:pr=z;aff=z.new_zeros((*z.shape[:-1],1))
        else:pr=F.normalize(self.m.project(z),dim=-1);aff=self.m.router(z)*8
        reads=torch.einsum('bqd,bkdm->bqkm',pr,M.reshape(len(q),self.K,self.D,self.V));logits=self.m.dec(reads[...,:16]);score=aff
        if self.V==24:
            logits=logits+self.extra(reads[...,16:]);score=aff+self.scorer(torch.cat((z[:,:,None].expand(-1,-1,self.K,-1),reads),-1)).squeeze(-1)
        weight=score.softmax(-1);logp=torch.logsumexp(logits.log_softmax(-1)+weight.clamp_min(1e-12).log()[...,None],dim=-2)
        return logp,reads,weight,pr,score
    def forward(self,x,q):
        M,fac=self.acquire(x);return self.retrieve(M,q),fac,M
@torch.no_grad()
def attribution(fac,pr,latest,events,K,D):
    k,v,g=fac;N,T,_=k.shape;E=events.shape[1];L=T//E;assert E*L==T;k=k.reshape(N,T,K,D);adj=pr[:,:,None,:].expand(-1,-1,K,-1).clone();coeff=[]
    for t in range(T-1,-1,-1):
        kt=k[:,t,None];a=(adj*kt).sum(-1)*g[:,t,None];coeff.append(a);adj=adj-a[...,None]*kt
    c=torch.stack(coeff[::-1],-1).reshape(N,2,K,E,L);rc=torch.einsum('bqkel,belv->bqkev',c,v.reshape(N,E,L,-1));norm=rc[...,:16].norm(dim=-1);cur=norm.gather(-1,latest[:,:,None,None].expand(-1,-1,K,1)).squeeze(-1);frac=cur/norm.sum(-1).clamp_min(1e-8);return rc,frac,(frac>.5)&(cur>1e-6)
def load(panel):return {k:torch.from_numpy(v).long() for k,v in dict(np.load(P/'tapes'/f'{panel}.npz')).items()}
def sample(d,i):return {k:v[i] for k,v in d.items()}
@torch.no_grad()
def evaluate(m,d):
    m.eval();out={};raw=[];err=0.
    for i in range(0,len(d['x']),32):
        dd=sample(d,slice(i,i+32));q=dd['q'];latest=dd['latest'];rows={}
        for kind in ('x','cx'):
            (logp,r,w,pr,s),fac,M=m(dd[kind],q);rc,frac,dom=attribution(fac,pr,latest,dd['owners'],m.K,m.D);err=max(err,float((rc.sum(-2)-r).abs().max()));assert err<1e-4
            # Weighted value-vector contribution, using actual learned mixture weights (decoder itself nonlinear).
            rr=(rc[...,:16]*w[...,None,None]).sum(2);norm=rr.norm(dim=-1);cur=norm.gather(-1,latest[...,None]).squeeze(-1);ff=cur/norm.sum(-1).clamp_min(1e-8);rows[kind]=logp.argmax(-1);rows[kind+'_dom']=(ff>.5)&(cur>1e-6);rows[kind+'_frac']=ff;rows[kind+'_bankdom']=dom.gather(-1,s.argmax(-1,keepdim=True)).squeeze(-1)
            if m.V==24:
                t=(r[...,16:]*w[...,None]).sum(-2);rows[kind+'_id']=m.ident(t).reshape(len(q),2,2,8).argmax(-1);rows[kind+'_version']=m.version(t).squeeze(-1)
            if kind=='x':
                rows['erased']=m.retrieve(torch.zeros_like(M),q)[0].argmax(-1);rows['fixed']=m.retrieve(M,q[:,:1].expand_as(q))[0].argmax(-1);rows['swapped']=m.retrieve(M,q.flip(1))[0].argmax(-1)
        raw.append({k:v.cpu() for k,v in rows.items()})
    raw={k:torch.cat([v[k] for v in raw]) for k in raw[0]};y=d['y'];cy=d['cy'];p=raw['x']==y;cf=raw['cx']==cy;both=p.all(-1)&cf.all(-1);same=d['same'].bool();out=dict(n=len(y),pairs=int(p.all(-1).sum()),cf_pairs=int(cf.all(-1).sum()),both_pairs=int(both.sum()),same_n=int(same.sum()),same_both=int((same&both).sum()),target_both=int((p[:,0]&cf[:,0]).sum()),other_both=int((p[:,1]&cf[:,1]).sum()),dom_pairs=int(raw['x_dom'].all(-1).sum()),correct_dom_pairs=int((p&raw['x_dom']).all(-1).sum()),cf_dom_pairs=int(raw['cx_dom'].all(-1).sum()),top_bank_dom_pairs=int(raw['x_bankdom'].all(-1).sum()),erased_pairs=int((raw['erased']==y).all(-1).sum()),fixed_distinct_pairs=int(((raw['fixed']==y).all(-1)&~same).sum()),swapped_pairs=int((raw['swapped']==y.flip(1)).all(-1).sum()),max_decomp_error=err)
    if m.V==24:
        ident=d['q'][...,1:3]-97;last=(d['latest']+1)*(d['x'].shape[1]//d['owners'].shape[1])-1;out.update(identity_pairs=int((raw['x_id']==ident).all(-1).all(-1).sum()),version_mae_bytes=float((raw['x_version']*128-last).abs().mean()))
    return out,{k:v.numpy() for k,v in raw.items()}
def train(job):
    arm,mode,seed=job;torch.set_num_threads(1);torch.manual_seed(seed+10100);m=Model(arm,mode,seed);m.train();opt=torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=.01);rng=torch.Generator().manual_seed(seed+10101);tapes={p:load(p) for p in SCHED};o=P/'runs'/f'{arm}-{mode}-{seed}';o.mkdir(parents=True,exist_ok=False);logs=[];start=time.perf_counter()
    for i in range(STEPS):
        t=tapes[SCHED[i%len(SCHED)]];ix=torch.randint(len(t['x']),(B,),generator=rng);d=sample(t,ix);cf=torch.rand(B,generator=rng)<.5;x=torch.where(cf[:,None],d['cx'],d['x']);y=torch.where(cf[:,None],d['cy'],d['y']);q=d['q'];(z,r,w,pr,s),fac,M=m(x,q);ce=F.nll_loss(z.flatten(0,1),y.flatten());loss=ce;il=vl=pl=torch.zeros(())
        if mode=='joint':
            tag=(w[...,None]*r[...,16:]).sum(-2);il=F.cross_entropy(m.ident(tag).reshape(-1,8),(q[...,1:3]-97).reshape(-1));last=((d['latest']+1)*(x.shape[1]//d['owners'].shape[1])-1)/128;vl=F.smooth_l1_loss(m.version(tag).squeeze(-1),last);_,_,dom=attribution(fac,pr,d['latest'],d['owners'],m.K,m.D);pl=F.binary_cross_entropy_with_logits(s,dom.float());loss=ce+.25*il+.25*vl+.15*pl
        opt.zero_grad(set_to_none=True);loss.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),1);assert torch.isfinite(gn);opt.step()
        if (i+1)%96==0:logs.append([i+1,float(ce.detach()),float(il.detach()),float(vl.detach()),float(pl.detach())]);print('STEP',arm,mode,seed,logs[-1],flush=True)
    save_file({k:v.detach().contiguous() for k,v in m.state_dict().items()},str(o/'weights.safetensors'));torch.save({'optimizer':opt.state_dict(),'rng':rng.get_state(),'torch_rng':torch.get_rng_state(),'step':STEPS},o/'resume.pt');m.load_state_dict(load_file(str(o/'weights.safetensors')),strict=True);metrics={};pred={}
    for panel in EVAL:
        metrics[panel],p=evaluate(m,load(panel));pred.update({panel+'__'+k:v for k,v in p.items()})
    np.savez_compressed(o/'predictions.npz',**pred);(o/'result.json').write_text(json.dumps(dict(arm=arm,mode=mode,seed=seed,steps=STEPS,targets=STEPS*B*2,params=sum(p.numel() for p in m.parameters()),state_bytes=64*m.V*4,sha=SHA(o/'weights.safetensors'),resume_sha=SHA(o/'resume.pt'),lock_sha=SHA(P/'LOCK.json'),seconds=time.perf_counter()-start,logs=logs,metrics=metrics),indent=2));print('DONE',arm,mode,seed,{p:metrics[p]['pairs'] for p in EVAL},flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if sys.argv[1]=='prep':prep()
    else:
        assert all(SHA(P/k)==v for k,v in json.loads((P/'LOCK.json').read_text()).items());from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(4) as ex:list(ex.map(train,itertools.product(ARMS,MODES,SEEDS)))
