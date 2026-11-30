import os,sys,itertools,re,json,hashlib,collections,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from safetensors.torch import load_file
import run009 as a,challenge009 as c,switch009 as sw
P=a.P;SHA=a.SHA; PRE8=a.PRE8

def independent_parse(x):
    s=bytes(x).strip(); sep=b';' if b';' in s else b'!' if b'!' in s else b'.';assert s.endswith(sep);rec=[]
    for piece in s.split(sep)[:-1]:
        assert len(piece) in (3,4) and 97<=piece[0]<=104 and 97<=piece[1]<=104 and 65<=piece[-1]<=72
        if len(piece)==4:assert piece[2] in (47,61)
        rec.append((piece[:2],piece[-1]))
    return rec

def audit_data():
    lock=json.loads((P/'LOCK.json').read_text());seen=set();priorrows=0
    for f,h in lock['prior_files'].items():
        assert SHA(f)==h
        with np.load(f,allow_pickle=False) as z:
            for k in ('x','cx','ax'):
                if k in z:
                    for x in z[k]:seen.add(tuple(sorted(dict(independent_parse(x)).items())));priorrows+=len(z[k]) if False else 1
    initial=len(seen);new={};targets=0;stress=0
    for folder in ('tapes','challenge_tapes','switch_tapes'):
        count=0
        for f in sorted((P/folder).glob('*.npz')):
            with np.load(f) as z:
                for x,cx,q,y,cy,pos,latest,owners,vals in zip(*[z[k] for k in ('x','cx','q','y','cy','isolated','latest','event_owner','event_value')]):
                    r=independent_parse(x);rc=independent_parse(cx);names=[bytes(t[1:3]) for t in q];d=dict(r);dc=dict(rc);assert list(y)==[d[k] for k in names] and list(cy)==[dc[k] for k in names];assert len(r)==len(rc) and sum(u!=v for u,v in zip(r,rc))==1;assert [i for i,(u,v) in enumerate(zip(r,rc)) if u!=v]==[int(pos[0])];assert list(latest)==[max(i for i,k in enumerate(r) if k[0]==n) for n in names];assert r[pos[0]]==r[pos[1]] and r[pos[0]][0]!=r[pos[2]][0] and r[pos[0]][1]==r[pos[2]][1] and int(pos[0])>int(pos[1]);assert len([v for n,v in r if n==names[0]])==3;assert [v for n,v in r if n==names[0]][1]!=r[pos[0]][1];assert list(owners)==[8*(n[0]-97)+n[1]-97 for n,v in r] and list(vals)==[v-65 for n,v in r];assert all(((n[0]+n[1]-194)%4==0)==f.name.startswith('held') for n,v in r);targets+=4;stress+=1
                    for rec in (r,rc):
                        k=tuple(sorted(dict(rec).items()));assert k not in seen,(folder,f.name);seen.add(k);count+=1
        new[folder]=count
    return dict(prior_rows=priorrows,prior_unique=initial,prior_files=len(lock['prior_files']),new_tables=new,target_values_checked=targets,stress_worlds=stress,overlap=0)

def delta_chunk(k,v,g,M):
    for kk,vv,gg in zip(k.split(32,1),v.split(32,1),g.split(32,1)):
        L=(gg*(kk@kk.transpose(-1,-2))).tril(-1);u=torch.linalg.solve_triangular(L,gg*(vv-kk@M),upper=False,unitriangular=True);M=M+kk.transpose(-1,-2)@u
    return M
@torch.no_grad()
def compact_state(m,ver,x,chunk):
    N,T=x.shape;M=torch.zeros(N,64,24);history=x[:,:0];pos=0
    for start in range(0,T,chunk):
        raw=x[:,start:start+chunk];seq=torch.cat((history,raw),1);h=m.local(seq)[:,-raw.shape[1]:];key,v,g=m.write(h).split([64,16,1],-1);key,_=m.keys(key);clock=torch.arange(pos,pos+len(raw[0]),dtype=h.dtype)/128;clock=torch.stack([torch.ones_like(clock),clock,clock.square()],-1).expand(N,-1,-1);tag=torch.cat([ver.proj(h),clock],-1);M=delta_chunk(key,torch.cat([v.tanh(),tag],-1),g.sigmoid(),M);pos+=raw.shape[1];history=seq[:,-4:].clone()
    return M
@torch.no_grad()
def compact_audit(m,ver,d):
    x=torch.as_tensor(d['x'][:8],dtype=torch.long);q=torch.as_tensor(d['q'][:8],dtype=torch.long);N,T=x.shape;K=m.nb;D=m.dim;M=compact_state(m,ver,x,T);C=compact_state(m,ver,x,7);serr=float((M-C).abs().max());assert serr<3e-5
    z=F.normalize(m.read(m.local(q.flatten(0,1))[:,-1]).reshape(N,2,64),dim=-1);aff=(m.router(z)*8).log_softmax(-1);pr=F.normalize(m.project(z),dim=-1);reads=torch.einsum('bqd,bkdm->bqkm',pr,C.reshape(N,K,D,24));r,t=reads.split([16,8],-1);r0,t0,z0,a0,w0,_,_,_,_,_,_=a.read_features(m,x,q,torch.as_tensor(d['latest'][:8],dtype=torch.long),torch.as_tensor(d['isolated'][:8],dtype=torch.long),torch.as_tensor(d['event_owner'][:8],dtype=torch.long));p=ver.project(t0);err=float((p-t).abs().max());rerr=float((r-r0).abs().max());assert max(err,rerr)<3e-5
    base,_,_,l=a.pack(m,r,t,z,aff,(t*aff.exp()[...,None]).sum(-2));w=(t*aff.exp()[...,None]).sum(-2)[...,None,:].expand_as(t);s=ver.net(torch.cat([base,t,w],-1)).squeeze(-1);base0,_,_,l0=a.pack(m,r0,t0,z0,a0,w0);s0=ver(base0,t0,w0[...,None,:].expand_as(t0),'tag');perr=float((s-s0).abs().max());assert perr<1e-4
    pred=(l.softmax(-1)*(aff+F.logsigmoid(s)).softmax(-1)[...,None]).sum(-2).argmax(-1);pred0=(l0.softmax(-1)*(a0+F.logsigmoid(s0)).softmax(-1)[...,None]).sum(-2).argmax(-1)
    return dict(streaming_max_error=serr,tag_read_max_error=err,value_read_max_error=rerr,score_max_error=perr,pred_matches=int((pred==pred0).sum()),pred_total=pred.numel())

def compare_arrays(stored,key,actual,stats):
    v=actual.numpy();p=stored[key];assert p.shape==v.shape;(stats.__setitem__('values',stats['values']+v.size));
    if np.issubdtype(v.dtype,np.floating):
        err=float(np.abs(v-p).max(initial=0));stats['maxfloat']=max(stats['maxfloat'],err);assert err<=1e-5,(key,err)
    else:assert np.array_equal(v,p),key

def scoreA_np(p,si,ip,y,prov,sc,p0,fixed):
    lab=prov.astype(bool);pred=sc>=.5;si0=si[:,0];o={'pairs':int((p==y).all(1).sum()),'answers':int((p==y).sum()),'tp':int((lab&pred).sum()),'fp':int((~lab&pred).sum()),'fn':int((lab&~pred).sum()),'tn':int((~lab&~pred).sum()),'top_prov':int(np.take_along_axis(lab,sc.argmax(-1)[...,None],axis=-1).sum()),'has_prov':int(lab.any(-1).sum()),'p0_pairs':int((p0==y).all(1).sum()),'fixed_pairs':int((fixed==y).all(1).sum()),'iso_all_correct':int(((si0>si[:,1])&(si0>si[:,2])).sum()),'iso_current_answer_correct':int((ip[:,0]==y[:,0]).sum())}
    for j,k in [(1,'stale'),(2,'wrong_owner')]:
        mask=(ip[:,0]==y[:,0])&(ip[:,j]==y[:,0]);win=si0>si[:,j];o[k+'_wins']=int(win.sum());o[k+'_matched_n']=int(mask.sum());o[k+'_matched_wins']=int((mask&win).sum())
    return o

def replay(job):
    arm,seed=job;torch.set_num_threads(1);m=a.parent(arm,seed);rdir=P/'runs'/f'{arm}-{seed}';r=json.loads((rdir/'result.json').read_text());models={};stats={'values':0,'maxfloat':0.,'A':0,'B':0,'C':0};compact=[];olds={};oldpred={};controls={};basepred={}
    # explicit historical 008D baseline readout, evaluated on the new A panels only
    os.environ['COG007_DIR']=str(a.OLD);sys.path.insert(0,str(PRE8));import run008 as old
    verifier=old.Score();verifier.load_state_dict(load_file(str(PRE8/'runs'/f'{arm}-{seed}'/'full.safetensors')),strict=True);verifier.eval()
    # historical comparator checkpoints are from 006, not matched warm-start continuations.
    if arm=='b4':
        for nm in ('delta','attention'):
            qdir=Path('/mnt/data/think006/work/runs')/f'{nm}-{seed}';rr=json.loads((qdir/'result.json').read_text());f=qdir/'weights.safetensors';assert SHA(f)==rr['sha'];mm=a.b.Bank('delta') if nm=='delta' else a.b.b.Recency();mm.load_state_dict(load_file(str(f)),strict=True);mm.eval().requires_grad_(False);controls[nm]=mm
    for mode in a.MODES:
        f=rdir/f'{mode}.safetensors';assert SHA(f)==r['modes'][mode]['checkpoint_sha'] and SHA(rdir/f'{mode}.pt')==r['modes'][mode]['resume_sha'];model=a.Verifier();model.load_state_dict(load_file(str(f)),strict=True);model.eval();models[mode]=model
    with np.load(rdir/'predictions.npz') as stored,torch.no_grad():
        for f in sorted((P/'tapes').glob('*.npz')):
            if f.stem.startswith('train'):continue
            d=dict(np.load(f));rr,ii,_=a.cache_panel(m,d);rc,ic,_=a.cache_panel(m,d,True);compact.append(compact_audit(m,models['tag'],d));
            for mode,mod in models.items():
                ro=a.score(mod,rr,ii,mode);co=a.score(mod,rc,ic,mode);mr=r['modes'][mode]['panels'][f.stem];mm=scoreA_np(ro['pred'].numpy(),ro['iso_score'].numpy(),ro['iso_pred'].numpy(),d['y'],ro['prov'].numpy(),ro['score'].numpy(),ro['p0'].numpy(),ro['fixed'].numpy());assert all(mr[k]==v for k,v in mm.items());assert mr['both_pairs']==int(((ro['pred'].numpy()==d['y']).all(-1)&(co['pred'].numpy()==d['cy']).all(-1)).sum());
                for tag,vals in [('orig',ro),('cf',co)]:
                    for k,v in vals.items():compare_arrays(stored,f'{mode}__{f.stem}__{tag}__{k}',v,stats)
            ys=[]
            for key in ('x','cx'):
                f8,l8,aff=old.cache(m,d[key],d['q']);s8=verifier(f8);ys.append(old.pred_select(l8,s8).numpy())
            oldpred[f.stem]=np.stack(ys,1);olds[f.stem]={'pairs':int((ys[0]==d['y']).all(1).sum()),'both_pairs':int(((ys[0]==d['y']).all(1)&(ys[1]==d['cy']).all(1)).sum())}
            for nm,mm in controls.items():
                pp=[]
                for key in ('x','cx'):
                    pp.append(torch.cat([mm(torch.as_tensor(d[key][j:j+64],dtype=torch.long),torch.as_tensor(d['q'][j:j+64],dtype=torch.long)).argmax(-1) for j in range(0,len(d['x']),64)]).numpy())
                basepred[f'{nm}__{f.stem}']=np.stack(pp,1)
    stats['A']=stats['values'];np.savez_compressed(rdir/'old008D_predictions.npz',**oldpred);np.savez_compressed(rdir/'historical_controls.npz',**basepred);(rdir/'old008D_metrics.json').write_text(json.dumps(olds,indent=2))
    for folder,cls,modset,cachedir,cachefn in [('challenge_runs',c.Challenge,c.MODES,'challenge_tapes',None),('switch_runs',sw.Switch,sw.MODES,'switch_tapes',None)]:
        rd=P/folder/f'{arm}-{seed}';res=json.loads((rd/'result.json').read_text());mods={};start=stats['values']
        for mode in modset:
            f=rd/f'{mode}.safetensors';assert SHA(f)==res['modes'][mode]['sha'] and SHA(rd/f'{mode}.pt')==res['modes'][mode]['resume_sha'];mod=cls();mod.load_state_dict(load_file(str(f)),strict=True);mod.eval();mods[mode]=mod
        with np.load(rd/'predictions.npz') as saved,torch.no_grad():
            for f in sorted((P/cachedir).glob('*.npz')):
                if folder=='challenge_runs':
                    d,pos,lab,pred,_=c.cache(m,f);pos=torch.as_tensor(pos);lab=torch.as_tensor(lab);compare_arrays(saved,f'{f.stem}__isolated_pred',pred,stats)
                    for mode,mod in mods.items():
                        s=mod(**d,mode=mode);sh=mod(**{**d,'base':d['base'].roll(1,0)},mode=mode);rh=mod(**{**d,'witness':d['witness'].roll(1,0)},mode=mode);ss=s.numpy();win1=ss[:,0]>ss[:,1];win2=ss[:,0]>ss[:,2];assert int((win1&win2).sum())==res['modes'][mode]['panels'][f.stem]['both'];assert int(win2.sum())==res['modes'][mode]['panels'][f.stem]['wrong'];
                        for k,v in [('score',s),('query_shuffle',sh),('reference_shuffle',rh)]:compare_arrays(saved,f'{mode}__{f.stem}__{k}',v,stats)
                else:
                    d,_,_=sw.cache(m,dict(np.load(f)));feat={k:d[k] for k in ('base','tag','witness')}
                    for mode,mod in mods.items():
                        s=mod(**feat,mode=mode);sh=mod(**{**feat,'base':torch.cat([feat['base'][...,:64].flip(1),feat['base'][...,64:]],-1)},mode=mode);rh=mod(**{**feat,'witness':feat['witness'].roll(1,0)},mode=mode);ss=s.numpy();pairs=(ss[:,0,0]>ss[:,0,1])&(ss[:,1,1]>ss[:,1,0]);assert int(pairs.sum())==res['modes'][mode]['panels'][f.stem]['pairs'];
                        for k,v in [('score',s),('query_swap',sh),('reference_shuffle',rh),('norm',d['base'][...,84]),('affinity',d['base'][...,80]),('pred',d['pred']),('bank',d['bank'])]:compare_arrays(saved,f'{mode}__{f.stem}__{k}',v,stats)
        stats['B' if folder=='challenge_runs' else 'C']=stats['values']-start
    out={'arm':arm,'seed':seed,'fits':len(a.MODES)+len(c.MODES)+len(sw.MODES),'stats':stats,'compact':compact};print('AUDITED',arm,seed,stats,flush=True);return out
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);data=audit_data();print('DATA AUDIT',data,flush=True);from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as pool:rows=list(pool.map(replay,itertools.product(a.ARMS,a.SEEDS)))
    (P/'AUDIT.json').write_text(json.dumps(dict(data=data,replay=rows,fits=sum(r['fits'] for r in rows),values_replayed=sum(r['stats']['values'] for r in rows),maxfloat=max(r['stats']['maxfloat'] for r in rows)),indent=2));print('AUDIT COMPLETE',sum(r['stats']['values'] for r in rows),flush=True)
