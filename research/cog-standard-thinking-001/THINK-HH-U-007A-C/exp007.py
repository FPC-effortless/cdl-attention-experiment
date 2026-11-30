import sys,json,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import bank006 as b
P=Path(__file__).resolve().parent; OLD=Path('/mnt/data/think006/work'); SHA=b.SHA
ARMS=('b4','b8bal','b8wide'); MODES=('top2','all'); SEEDS=b.SEEDS; STEPS=400; B=128
b.P=OLD

def prep():
    t=P/'tapes';t.mkdir();seen,n=b.prior()
    for folder in ('tapes','gate_tapes'):
        for f in (OLD/folder).glob('*.npz'):
            with np.load(f) as z:
                for k in ('x','cx','ax'):
                    if k in z:
                        seen.update(b.canonical(x) for x in z[k]);n+=len(z[k])
    prior=len(seen);rng=np.random.default_rng(770026);count=0
    for domain in ('familiar','held'):
        for s in (0,1,2):
            for load in ((4,8,16,24) if domain=='familiar' else (4,8,16)) if s!=2 else (8,):
                d=b.b.gen(rng,load,128,held=domain=='held',syntax=s,seen=seen,add=True)
                for xx,yy in ((d['x'],d['y']),(d['cx'],d['cy'])):
                    for x,q,y in zip(xx,d['q'],yy):assert np.array_equal(b.au.labels(b.au.parse(x),q)[0],y);count+=1
                np.savez_compressed(t/f'{domain}-s{s}-{load}.npz',**{k:v for k,v in d.items() if k!='worlds'})
    assert len(seen)-prior==count
    parents={};inputs={}
    for seed in SEEDS:
        for arm in (*ARMS,'delta','attention'):
            f=OLD/'runs'/f'{arm}-{seed}'/'weights.safetensors';r=json.loads((f.parent/'result.json').read_text());assert SHA(f)==r['sha'];parents[f'{arm}-{seed}']=r['sha']
        for s,load in b.SCHEDULE:
            f=OLD/'tapes'/f'train-{seed}-{s}-{load}.npz';inputs[f.name]=SHA(f)
    (P/'SPLIT.json').write_text(json.dumps(dict(prior_inputs=n,prior_unique=prior,new_tables=count,overlap=0,panels=len(list(t.glob('*')))),indent=2))
    (P/'PREFIT.json').write_text(json.dumps(dict(source={f.name:SHA(f) for f in [P/'exp007.py',P/'PROTOCOL.md',P/'bank006.py',P/'run.py',P/'extend.py',P/'audit005.py']},parents=parents,training=inputs,evaluation={f.name:SHA(f) for f in t.glob('*')}),indent=2));print('PREPARED',count,flush=True)

def parent(arm,seed):
    m,_=b.make(arm,seed);f=OLD/'runs'/f'{arm}-{seed}'/'weights.safetensors';assert SHA(f)==json.loads((P/'PREFIT.json').read_text())['parents'][f'{arm}-{seed}'];m.load_state_dict(load_file(str(f)),strict=True);m.eval();m.requires_grad_(False);return m

def features(m,M,q,mode='all'):
    z=F.normalize(m.read(m.local(q.flatten(0,1))[:,-1]).reshape(len(q),q.shape[1],64),dim=-1)
    aff=m.router(z)*8;lp=aff.log_softmax(-1);project=F.normalize(m.project(z),dim=-1)
    bank=M.reshape(len(M),m.nb,m.dim,16)
    inds=aff.topk(2 if mode=='top2' else m.nb,dim=-1).indices
    selected=bank[torch.arange(len(M),device=M.device)[:,None,None],inds]
    v=(project[:,:,None,None,:]@selected).squeeze(-2);logits=m.dec(v);lpa=lp.gather(-1,inds)
    feat=torch.cat([z[:,:,None,:].expand(-1,-1,inds.size(-1),-1),v,lpa[...,None],v.square().mean(-1,keepdim=True).sqrt(),selected.square().mean((-1,-2)).sqrt()[...,None]],-1)
    return feat,logits,lpa,inds

class Arb(nn.Module):
    def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(83,64),nn.GELU(),nn.Linear(64,1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,feat,logits,aff):
        w=(aff+self.net(feat).squeeze(-1)).log_softmax(-1);return torch.logsumexp(w[...,None]+logits.log_softmax(-1),dim=-2),w

@torch.no_grad()
def cache(m,seed):
    fs=[];ls=[];as_=[];ys=[]
    for s,load in b.SCHEDULE:
        p=OLD/'tapes'/f'train-{seed}-{s}-{load}.npz';assert SHA(p)==json.loads((P/'PREFIT.json').read_text())['training'][p.name];d=b.a.load(p)
        for j in range(0,512,64):
            sl=slice(j,j+64);x=torch.cat([d['x'][sl],d['ax'][sl]]);q=torch.cat([d['q'][sl],d['q'][sl]]);y=torch.cat([d['y'][sl],d['ay'][sl]])
            f,l,a,_=features(m,m.acquire(x),q);fs.append(f.flatten(0,1));ls.append(l.flatten(0,1));as_.append(a.flatten(0,1));ys.append(y.flatten())
    return tuple(torch.cat(v) for v in (fs,ls,as_,ys))
@torch.no_grad()
def score(m,arbs,d):
    modes=['top1','top2mix','allmean','allaff','confidence','learn_top2','learn_all','oracle','oracle_sham'];pred={k:[] for k in modes};ys=d['y'];y2=d['cy']
    for off in range(0,len(ys),64):
        sl=slice(off,off+64);x,q,cx=d['x'][sl],d['q'][sl],d['cx'][sl];M=m.acquire(x);C=m.acquire(cx);out={k:[] for k in modes}
        for z,lab in [(M,ys[sl]),(C,y2[sl]),(M*0,ys[sl]),(M.roll(1,0),ys[sl])]:
            f,l,a,_=features(m,z,q);prob=l.softmax(-1)
            p0=l[:,:,0].argmax(-1);p2=(prob[:,:,:2]*a[:,:,:2].softmax(-1)[...,None]).sum(-2).argmax(-1);pm=prob.mean(-2).argmax(-1);pa=(prob*a.softmax(-1)[...,None]).sum(-2).argmax(-1);conf=prob.amax(-1).argmax(-1);pc=l.argmax(-1).gather(-1,conf[...,None]).squeeze(-1)
            pL2=arbs['top2'](f[:,:,:2],l[:,:,:2],a[:,:,:2])[0].argmax(-1);pLa=arbs['all'](f,l,a)[0].argmax(-1)
            hit=l.argmax(-1).eq(lab[...,None]).any(-1);po=torch.where(hit,lab,p0)
            sham=lab.roll(1,0);sh=torch.where(l.argmax(-1).eq(sham[...,None]).any(-1),sham,p0)
            for k,v in zip(modes,[p0,p2,pm,pa,pc,pL2,pLa,po,sh]):out[k].append(v)
        assert torch.equal(out['top1'][0],m.answer(M,q).argmax(-1));assert torch.equal(out['top1'][1],m.answer(C,q).argmax(-1))
        for k in modes:pred[k].append(torch.stack(out[k],1))
    return {k:torch.cat(v).numpy().astype(np.uint8) for k,v in pred.items()}

def metrics(p,d):
    p=torch.as_tensor(p);y,cy=d['y'],d['cy'];o=p[:,0]==y;c=p[:,1]==cy;pair=o.all(-1);cp=c.all(-1);return dict(n=len(y),answers=int(o.sum()),pairs=int(pair.sum()),cf_pairs=int(cp.sum()),both_pairs=int((pair&cp).sum()),revision_pairs=int((pair&d['rev']).sum()),n_revision=int(d['rev'].sum()),unchanged_both=int((o[:,1]&c[:,1]).sum()),erased_pairs=int((p[:,2]==y).all(-1).sum()),shuffled_pairs=int((p[:,3]==y).all(-1).sum()))

def job(item):
    arm,seed=item;torch.set_num_threads(1);torch.manual_seed(seed);m=parent(arm,seed);path=P/'runs'/f'{arm}-{seed}';path.mkdir(parents=True);f,l,a,y=cache(m,seed);arbs={};train={}
    for mode in MODES:
        torch.manual_seed(seed+7000);model=Arb();opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01);rng=torch.Generator().manual_seed(seed+72);log=[];start=time.perf_counter();N=2 if mode=='top2' else m.nb
        for i in range(STEPS):
            j=torch.randint(len(y),(B,),generator=rng);z,_=model(f[j,:N],l[j,:N],a[j,:N]);loss=F.nll_loss(z,y[j]);opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1);assert torch.isfinite(gn);opt.step()
            if (i+1)%100==0:log.append([i+1,float(loss.detach()),float(gn)])
        weight=path/f'{mode}.safetensors';save_file(model.state_dict(),str(weight));torch.save({'optimizer':opt.state_dict(),'rng':rng.get_state(),'step':STEPS},path/f'{mode}-resume.pt');model2=Arb();model2.load_state_dict(load_file(str(weight)),strict=True);model2.eval();arbs[mode]=model2;train[mode]=dict(params=sum(p.numel() for p in model.parameters()),targets=STEPS*B,log=log,seconds=time.perf_counter()-start,sha=SHA(weight),resume_sha=SHA(path/f'{mode}-resume.pt'))
    del f,l,a,y
    results={};pred={}
    for file in sorted((P/'tapes').glob('*.npz')):
        d=b.a.load(file);pr=score(m,arbs,d);results[file.stem]={k:metrics(v,d) for k,v in pr.items() if k!='oracle_sham'};pred.update({file.stem+'__'+k:v for k,v in pr.items()});
    np.savez_compressed(path/'predictions.npz',**pred);(path/'result.json').write_text(json.dumps(dict(arm=arm,seed=seed,parent_sha=json.loads((P/'PREFIT.json').read_text())['parents'][f'{arm}-{seed}'],train=train,metrics=results),indent=2));print('DONE',arm,seed,{k:{i:v['pairs'] for i,v in r.items()} for k,r in results.items() if k in ['held-s0-8','held-s1-8','familiar-s0-24']},flush=True)

def control(item):
    arm,seed=item;torch.set_num_threads(1);m=parent(arm,seed);path=P/'runs'/f'{arm}-{seed}';path.mkdir(parents=True);results={};pr={}
    with torch.no_grad():
        for f in sorted((P/'tapes').glob('*.npz')):
            d=b.a.load(f);out=[]
            for j in range(0,len(d['y']),64):
                sl=slice(j,j+64);x,q,cx=d['x'][sl],d['q'][sl],d['cx'][sl];M=m.acquire(x);C=m.acquire(cx);out.append(torch.stack([m.answer(z,q).argmax(-1) for z in (M,C,b.a.erase(M,arm),b.a.shuffle(M,arm))],1))
            p=torch.cat(out).numpy().astype(np.uint8);pr[f.stem+'__direct']=p;results[f.stem]={'direct':metrics(p,d)}
    np.savez_compressed(path/'predictions.npz',**pr);(path/'result.json').write_text(json.dumps(dict(arm=arm,seed=seed,metrics=results),indent=2));print('CONTROL',arm,seed,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if sys.argv[1]=='prep':prep()
    else:
        from concurrent.futures import ProcessPoolExecutor
        lock=json.loads((P/'PREFIT.json').read_text());assert all(SHA(P/k)==v for k,v in lock['source'].items());assert all(SHA(P/'tapes'/k)==v for k,v in lock['evaluation'].items())
        with ProcessPoolExecutor(3) as ex:list(ex.map(job,[(arm,s) for arm in ARMS for s in SEEDS]));list(ex.map(control,[(a,s) for a in ['delta','attention'] for s in SEEDS]))
