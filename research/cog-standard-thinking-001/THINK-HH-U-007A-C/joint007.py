import sys,json,time,itertools
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import exp007 as a
b=a.b;P=a.P;OLD=a.OLD;SHA=a.SHA;SEEDS=a.SEEDS;ARMS=('b4','b8bal');STEPS=300;B=16

def prep():
    t=P/'joint_tapes';t.mkdir();seen,n=b.prior()
    for folder in (OLD/'tapes',OLD/'gate_tapes',P/'tapes'):
        for f in folder.glob('*.npz'):
            with np.load(f) as z:
                for k in ('x','cx','ax'):
                    if k in z:seen.update(b.canonical(x) for x in z[k]);n+=len(z[k])
    prior=len(seen);rng=np.random.default_rng(771026);count=0
    for dom in ('familiar','held'):
        for s in (0,1,2):
            for load in ((4,8,16,24) if dom=='familiar' else (4,8,16)) if s!=2 else (8,):
                d=b.b.gen(rng,load,128,held=dom=='held',syntax=s,seen=seen,add=True)
                for xx,yy in ((d['x'],d['y']),(d['cx'],d['cy'])):
                    for x,q,y in zip(xx,d['q'],yy):assert np.array_equal(b.au.labels(b.au.parse(x),q)[0],y);count+=1
                np.savez_compressed(t/f'{dom}-s{s}-{load}.npz',**{k:v for k,v in d.items() if k!='worlds'})
    assert len(seen)-prior==count
    (P/'JOINT_SPLIT.json').write_text(json.dumps(dict(prior_inputs=n,prior_unique=prior,new_tables=count,overlap=0,panels=len(list(t.glob('*')))),indent=2))
    (P/'JOINT_PREFIT.json').write_text(json.dumps(dict(source={f.name:SHA(f) for f in [P/'joint007.py',P/'JOINT_PROTOCOL.md',P/'exp007.py',P/'PREFIT.json',P/'refine.py']},evaluation={f.name:SHA(f) for f in t.glob('*')}),indent=2));print('PREPARED JOINT',count,flush=True)

def train_logits(m,x,q,y,soft,cycle):
    M=m.acquire(x)
    # All-bank reads in original index order, differentiable affinity and writer.
    z=F.normalize(m.read(m.local(q.flatten(0,1))[:,-1]).reshape(len(q),q.shape[1],64),dim=-1)
    p=(m.router(z)*8).log_softmax(-1);pr=F.normalize(m.project(z),dim=-1);bank=M.reshape(len(M),m.nb,m.dim,16)
    v=torch.einsum('bqd,bkdm->bqkm',pr,bank);l=m.dec(v).log_softmax(-1)
    if soft:out=torch.logsumexp(p[...,None]+l,dim=-2);ce=F.nll_loss(out.flatten(0,1),y.flatten())
    else:ce=F.cross_entropy(m.answer(M,q).flatten(0,1),y.flatten())
    teacher=(p+l.gather(-1,y[:,:,None,None].expand(-1,-1,m.nb,1)).squeeze(-1)).detach().softmax(-1)
    teacher=(teacher[:B]+teacher[B:])/2;teacher=torch.cat([teacher,teacher]);kl=(teacher*(teacher.clamp_min(1e-10).log()-p)).sum(-1).mean()
    return ce+(.25*kl if cycle else 0),ce,kl

@torch.no_grad()
def evaluate(m):
    r={};pred={};route={}
    for f in sorted((P/'joint_tapes').glob('*.npz')):
        d=b.a.load(f);out={k:[] for k in ('top1','top2','all','oracle')};di=[]
        for off in range(0,len(d['y']),64):
            sl=slice(off,off+64);x,q,cx=d['x'][sl],d['q'][sl],d['cx'][sl];M=m.acquire(x);C=m.acquire(cx);tmp={k:[] for k in out}
            for z,lab in ((M,d['y'][sl]),(C,d['cy'][sl]),(M*0,d['y'][sl]),(M.roll(1,0),d['y'][sl])):
                _,l,aff,_=a.features(m,z,q);prob=l.softmax(-1);p0=l[:,:,0].argmax(-1);p2=(prob[:,:,:2]*aff[:,:,:2].softmax(-1)[...,None]).sum(-2).argmax(-1);pa=(prob*aff.softmax(-1)[...,None]).sum(-2).argmax(-1);po=torch.where(l.argmax(-1).eq(lab[...,None]).any(-1),lab,p0)
                for k,p in zip(tmp,(p0,p2,pa,po)):tmp[k].append(p)
            assert torch.equal(tmp['top1'][0],m.answer(M,q).argmax(-1))
            for k in out:out[k].append(torch.stack(tmp[k],1))
            k,v,g,rb=m.factors(x);qr=m.query(q)[1].argmax(-1).numpy();rb=rb.argmax(-1).numpy();g=g.squeeze(-1).numpy()
            for xx,qq,rs,gs,qqr in zip(x.numpy(),q.numpy(),rb,g,qr):
                recs={}
                for rec in b.au.record.finditer(bytes(xx.astype(np.uint8)).decode().strip()):
                    name=rec.group(1) or rec.group(3) or rec.group(5);lo,hi=rec.span();bn=np.bincount(rs[lo:hi],weights=gs[lo:hi],minlength=m.nb).argmax();recs.setdefault(name,[]).append(int(bn))
                names=[b.au.query.fullmatch(bytes(z.astype(np.uint8)).decode()).group(1) for z in qq];loads=np.bincount([v[-1] for v in recs.values()],minlength=m.nb);di.append([sum(recs[n][-1]==r0 for n,r0 in zip(names,qqr)),sum(len(set(v))==1 for v in recs.values() if len(v)>1),sum(len(v)>1 for v in recs.values()),int((loads>0).sum()),int(loads.max())])
        r[f.stem]={};route[f.stem]=np.array(di,dtype=np.int16)
        for k,parts in out.items():
            p=torch.cat(parts).numpy().astype(np.uint8);pred[f.stem+'__'+k]=p;r[f.stem][k]=a.metrics(p,d)
        r[f.stem]['routing_sum']=route[f.stem].sum(0).tolist()
    return r,pred,route

def fit(job):
    arm,seed,soft,cycle=job;torch.set_num_threads(1);torch.manual_seed(seed);m=a.parent(arm,seed);m.requires_grad_(True);m.train();out=P/'joint_runs'/f'{arm}-{seed}-s{soft}-c{cycle}';out.mkdir(parents=True);opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.01);tapes={k:b.a.load(OLD/'tapes'/f'train-{seed}-{k[0]}-{k[1]}.npz') for k in b.SCHEDULE};start=time.perf_counter();log=[]
    for i in range(STEPS):
        d=tapes[b.SCHEDULE[i%10]];j=i//10*B;sl=slice(j,j+B);x=torch.cat([d['x'][sl],d['ax'][sl]]);q=torch.cat([d['q'][sl],d['q'][sl]]);y=torch.cat([d['y'][sl],d['ay'][sl]])
        loss,ce,kl=train_logits(m,x,q,y,soft,cycle);opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1);assert torch.isfinite(gn);opt.step()
        if (i+1)%100==0:log.append([i+1,float(ce.detach()),float(kl.detach()),float(gn)])
    sec=time.perf_counter()-start;save_file(m.state_dict(),str(out/'weights.safetensors'));torch.save({'optimizer':opt.state_dict(),'rng':torch.get_rng_state(),'step':STEPS},out/'resume.pt');m.load_state_dict(load_file(str(out/'weights.safetensors')),strict=True);m.eval();r,pr,route=evaluate(m);np.savez_compressed(out/'predictions.npz',**pr);np.savez_compressed(out/'routing.npz',**route);(out/'result.json').write_text(json.dumps(dict(arm=arm,seed=seed,soft=soft,cycle=cycle,targets=STEPS*B*4,steps=STEPS,log=log,seconds=sec,sha=SHA(out/'weights.safetensors'),resume_sha=SHA(out/'resume.pt'),parent_sha=json.loads((P/'PREFIT.json').read_text())['parents'][f'{arm}-{seed}'],metrics=r),indent=2));print('DONE',job,{k:{i:v['pairs'] for i,v in r[k].items() if i!='routing_sum'} for k in ['held-s0-8','held-s1-8','familiar-s0-24']},flush=True)

def control(job):
    arm,seed=job;torch.set_num_threads(1);m=a.parent(arm,seed);path=P/'joint_controls'/f'{arm}-{seed}';path.mkdir(parents=True)
    if arm in ARMS:r,pr,route=evaluate(m);np.savez_compressed(path/'routing.npz',**route)
    else:
        r={};pr={}
        with torch.no_grad():
            for f in sorted((P/'joint_tapes').glob('*.npz')):
                d=b.a.load(f);out=[]
                for j in range(0,len(d['y']),64):
                    sl=slice(j,j+64);x,q,cx=d['x'][sl],d['q'][sl],d['cx'][sl];M=m.acquire(x);C=m.acquire(cx);out.append(torch.stack([m.answer(z,q).argmax(-1) for z in (M,C,b.a.erase(M,arm),b.a.shuffle(M,arm))],1))
                p=torch.cat(out).numpy().astype(np.uint8);pr[f.stem+'__direct']=p;r[f.stem]={'direct':a.metrics(p,d)}
    np.savez_compressed(path/'predictions.npz',**pr);(path/'result.json').write_text(json.dumps(dict(arm=arm,seed=seed,metrics=r),indent=2));print('CONTROL',job,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if sys.argv[1]=='prep':prep()
    else:
        from concurrent.futures import ProcessPoolExecutor
        lock=json.loads((P/'JOINT_PREFIT.json').read_text());assert all(SHA(P/k)==v for k,v in lock['source'].items());assert all(SHA(P/'joint_tapes'/k)==v for k,v in lock['evaluation'].items())
        with ProcessPoolExecutor(4) as ex:list(ex.map(fit,itertools.product(ARMS,SEEDS,(0,1),(0,1))));list(ex.map(control,itertools.product((*ARMS,'delta','attention'),SEEDS)))
