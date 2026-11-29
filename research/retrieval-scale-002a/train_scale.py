"""Source-locked calibration and staged, paired MQAR retrieval training."""
import argparse, hashlib, itertools, json, math, os, resource, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from scaled_models import build,count,bytes_of,same
from data import load,verify,digest,swap
HERE=Path(__file__).resolve().parent
WIDTHS=(96,448); ARMS=('HH','GQA'); RATES=(.0015,.003,.01); CAL_SEED=9403; SEEDS=(9503,9517,9533); BATCH=128
SRC=('model.py','scaled_models.py','data.py','CORPUS.json','train_scale.py','PROTOCOL.md','bench_resource.py')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def lock():return {p:sha(HERE/p) for p in SRC}
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def data_panel(root,label):
    c=json.loads((HERE/'CORPUS.json').read_text())['panels'][label];d=np.load(root/(label+'.npz'));a=tuple(d[k] for k in ('x','y','q'));assert list(map(digest,a))==[c[k] for k in ('x','y','query_positions')];return a
@torch.inference_mode()
def evaluate(m,panel):
    m.eval();x,y,q=panel;a,b=swap(x,y,q);ps=[];qs=[];total=0.
    for xx,yy,output in ((x,y,ps),(a,b,qs)):
        for s in range(0,len(xx),BATCH):
            xt=torch.from_numpy(xx[s:s+BATCH]);yt=torch.from_numpy(yy[s:s+BATCH]);h,_=m.features(xt);z=F.linear(h[yt!=-100],m.parent.core.emb.weight);t=yt[yt!=-100]
            if output is ps:total+=float(F.cross_entropy(z,t,reduction='sum'))
            output.append(z.argmax(-1).reshape(len(xt),4).numpy())
    p=np.concatenate(ps);p2=np.concatenate(qs);y0=y[y!=-100].reshape(-1,4);y1=b[b!=-100].reshape(-1,4)
    # Each row's query positions in key-index order; identify the two affected columns in temporal order.
    ix=np.argsort(np.argsort(q,axis=1),axis=1)[:,:2];hits=p==y0;hits2=p2==y1;affected=np.arange(len(x))[:,None]
    pairs=(hits[affected,ix]&hits2[affected,ix]).all(1);changes=(p[affected,ix]!=p2[affected,ix]).all(1)
    return dict(n=len(x),query=int(hits.sum()),family=int(hits.all(1).sum()),paired=int(pairs.sum()),changed=int(changes.sum()),nll=total/(len(x)*4)),dict(before=p,after=p2,targets_before=y0,targets_after=y1,affected=ix)
def opt(m,rate):return torch.optim.AdamW(m.parameters(),lr=rate,weight_decay=.1)
def update(m,o,x,y):
    m.train();o.zero_grad(set_to_none=True);l=m.query_loss(x,y);assert torch.isfinite(l);l.backward();g=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(g);o.step();return float(l.detach()),float(g)
def preflight(root):
    root.mkdir(parents=True,exist_ok=False);sets=[];audit={}
    for name in ('train','development'):
        x,y,q=load(name);verify(x,y,q);h={hashlib.sha256(a.tobytes()).digest() for a in x};assert len(h)==len(x) and all(not h&b for b in sets);sets.append(h);np.savez_compressed(root/(name+'.npz'),x=x,y=y,q=q);audit[name]=dict(n=len(x),hashes=list(map(digest,(x,y,q))))
    results=[];x,y,_=data_panel(root,'development');xt=torch.from_numpy(x[:BATCH]);yt=torch.from_numpy(y[:BATCH]);xx=xt[:2]
    for w,arm in itertools.product(WIDTHS,ARMS):
        m,target=build(w,arm,CAL_SEED);m.eval()
        with torch.no_grad():
            z,s=m(xx,carry=True);a,st=m(xx[:,:23],carry=True);b,_=m(xx[:,23:],st,True);err=float((z-torch.cat((a,b),1)).abs().max());f=xx.clone();f[:,32:]=0;causal=float((z[:,:32]-m(f)[:,:32]).abs().max());assert max(err,causal)<3e-5
            full=F.cross_entropy(z.flatten(0,1),yt[:2].flatten());sparse=m.query_loss(xx,yt[:2]);assert abs(float(full-sparse))<1e-5
        o=opt(m,.003);update(m,o,xt,yt);p=root/'restart.pt';torch.save(dict(weights=m.state_dict(),optimizer=o.state_dict(),rng=torch.get_rng_state()),p);r=update(m,o,xt,yt);ck=torch.load(p,weights_only=True);n,_=build(w,arm,CAL_SEED);n.load_state_dict(ck['weights']);oo=opt(n,.003);oo.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng']);rr=update(n,oo,xt,yt);assert r==rr and same(n.state_dict(),m.state_dict()) and same(oo.state_dict(),o.state_dict());p.unlink();results.append(dict(width=w,arm=arm,parameters=count(m),state_bytes=bytes_of(s)//len(xx),streaming_error=err,causal_error=causal,restart_exact=True));print(results[-1],flush=True);del m,n,o,oo,ck
    dump(root/'preflight.json',dict(source=lock(),data=audit,checks=results,scientific_fits=0))
def receipt_ok(p):
    r=json.loads((p/'result.json').read_text());assert r['source']==lock() and r['terminal'] and r['reload_verified'];assert sha(p/'checkpoint.pt')==r['checkpoint_sha256'] and sha(p/'model.safetensors')==r['model_sha256'] and sha(p/'predictions.npz')==r['predictions_sha256'];return r

def fit(root,out,w,arm,rate,seed,stage,previous=None):
    out.mkdir(parents=True,exist_ok=False);pr=json.loads((root/'preflight.json').read_text());assert pr['source']==lock() and len(pr['checks'])==4
    train=data_panel(root,'train');dev=data_panel(root,'development');x,y,_=train; m,target=build(w,arm,seed);o=opt(m,rate);sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=64,eta_min=0)
    start=0;history=[];updates=0;order=hashlib.sha256();kind='calibration' if seed==CAL_SEED else 'confirmation';assert (kind=='calibration' and stage==1) or (kind=='confirmation' and seed in SEEDS and stage in (1,2,3))
    if stage>1:
        r=receipt_ok(previous);assert (r['width'],r['arm'],r['rate'],r['seed'],r['stage'],r['kind'])==(w,arm,rate,seed,stage-1,kind);ck=torch.load(previous/'checkpoint.pt',weights_only=True);m.load_state_dict(ck['weights'],strict=True);o.load_state_dict(ck['optimizer']);sch.load_state_dict(ck['schedule']);torch.set_rng_state(ck['rng']);start=ck['epoch'];history=ck['history'];updates=ck['updates'];assert start==3*(stage-1)
    # Regenerate and hash the complete deterministic order, including earlier stages.
    t=time.monotonic();last=None
    for ep in range(3*stage):
        perm=np.random.default_rng(seed+77191+ep).permutation(len(x));order.update(perm.astype('<i8').tobytes())
        if ep<start:continue
        before=time.monotonic();loss_sum=0;clipped=0
        for j in range(0,len(perm),BATCH):
            ix=perm[j:j+BATCH];l,g=update(m,o,torch.from_numpy(x[ix]),torch.from_numpy(y[ix]));loss_sum+=l*len(ix);clipped+=int(g>1.);updates+=1
            if updates%256==0:print(json.dumps(dict(epoch=ep+1,updates=updates,loss=l)),flush=True)
        sch.step();metrics,last=evaluate(m,dev);history.append(dict(epoch=ep+1,loss=loss_sum/len(x),clipped_updates=clipped,dev=metrics,seconds=time.monotonic()-before));print('EPOCH',ep+1,metrics,flush=True)
        tmp=out/'checkpoint.tmp';torch.save(dict(weights=m.state_dict(),optimizer=o.state_dict(),schedule=sch.state_dict(),rng=torch.get_rng_state(),epoch=ep+1,history=history,updates=updates),tmp);tmp.replace(out/'checkpoint.pt')
    save_file({k:v.detach().contiguous().clone() for k,v in m.state_dict().items()},str(out/'model.safetensors'));n,_=build(w,arm,seed);n.load_state_dict(load_file(str(out/'model.safetensors')),strict=True);ck=torch.load(out/'checkpoint.pt',weights_only=True);assert same(n.state_dict(),ck['weights']) and same(n.state_dict(),m.state_dict());check_opt=opt(n,rate);check_opt.load_state_dict(ck['optimizer']);assert same(check_opt.state_dict(),o.state_dict());again,raw=evaluate(n,dev);assert again==history[-1]['dev'] and all(np.array_equal(last[k],raw[k]) for k in last)
    np.savez_compressed(out/'predictions.npz',**raw);result=dict(kind=kind,width=w,arm=arm,seed=seed,rate=rate,stage=stage,epochs=3*stage,parameters=count(m),targets=3*stage*len(x)*4,input_symbols=3*stage*len(x)*64,unique_sequences=len(x),updates=updates,order_sha256=order.hexdigest(),source=lock(),history=history,dev=again,checkpoint_sha256=sha(out/'checkpoint.pt'),model_sha256=sha(out/'model.safetensors'),predictions_sha256=sha(out/'predictions.npz'),terminal=True,reload_verified=True,stage_seconds=time.monotonic()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,run=os.environ.get('GITHUB_RUN_ID'),commit=os.environ.get('GITHUB_SHA'));dump(out/'result.json',result);print('STAGE_TERMINAL',json.dumps(result),flush=True)

def select(root,out):
    rows=[receipt_ok(p.parent) for p in root.rglob('result.json')];expected=set(itertools.product(WIDTHS,ARMS,RATES));assert {(r['width'],r['arm'],r['rate']) for r in rows}==expected and len(rows)==12
    assert all(r['kind']=='calibration' and r['seed']==CAL_SEED and r['epochs']==3 and r['targets']==1200000 for r in rows)
    assert len({r['order_sha256'] for r in rows})==1
    selections=[]
    for w,arm in itertools.product(WIDTHS,ARMS):
        a=[r for r in rows if (r['width'],r['arm'])==(w,arm)];best=min(a,key=lambda r:(-r['dev']['paired'],r['dev']['nll'],r['rate']));selections.append(dict(width=w,arm=arm,rate=best['rate'],dev=best['dev'],edge=best['rate'] in (min(RATES),max(RATES))))
    result=dict(status='CALIBRATION_ONLY',fits=12,source=lock(),selection=selections,results=rows,warning='Dev-only selection, one seed, no architecture qualification. Grid edges retained for later refinement.');dump(out/'selection.json',result);print(json.dumps(dict(selection=selections),indent=2),flush=True)

def compare(root,selection,out):
    s=json.loads((selection/'selection.json').read_text());assert s['source']==lock();rates={(r['width'],r['arm']):r['rate'] for r in s['selection']};rows=[receipt_ok(p.parent) for p in root.rglob('result.json')];assert len(rows)==12 and {(r['width'],r['arm'],r['seed']) for r in rows}==set(itertools.product(WIDTHS,ARMS,SEEDS));assert all(r['epochs']==9 and r['kind']=='confirmation' and r['targets']==3600000 and r['rate']==rates[r['width'],r['arm']] for r in rows)
    for seed in SEEDS:assert len({r['order_sha256'] for r in rows if r['seed']==seed})==1
    # Audit opened only after complete nine-pass receipts. Old audit was used to qualify legacy models, not tune these fits.
    audit=load('audit');verify(*audit);out.mkdir(parents=True,exist_ok=False);results=[]
    for p in sorted(root.rglob('result.json')):
        r=receipt_ok(p.parent);m,_=build(r['width'],r['arm'],r['seed']);m.load_state_dict(load_file(str(p.parent/'model.safetensors')),strict=True);metrics,raw=evaluate(m,audit);fn=f"{r['width']}-{r['arm']}-{r['seed']}.npz";np.savez_compressed(out/fn,**raw);results.append(dict(width=r['width'],arm=r['arm'],seed=r['seed'],parameters=r['parameters'],dev=r['dev'],audit=metrics,raw=fn,raw_sha256=sha(out/fn),checkpoint_sha256=r['checkpoint_sha256'],source=r['source']));print(results[-1]['width'],results[-1]['arm'],results[-1]['seed'],metrics,flush=True)
    gates={str(w):all(r['audit']['paired']>=.9*r['audit']['n'] for r in results if r['width']==w and r['arm']=='GQA') for w in WIDTHS};dump(out/'comparison.json',dict(status='NINE_PASS_RETRIEVAL_DEVELOPMENT',fits=12,gqa_gate=gates,results=results,warning='Require competent GQA all three seeds at width for COG-specific comparison. Reused fixed audit; 36-pass and fresh confirmation panels pending.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('preflight','train','select','compare'));p.add_argument('--data',type=Path);p.add_argument('--input',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--width',type=int,choices=WIDTHS);p.add_argument('--arm',choices=ARMS);p.add_argument('--rate',type=float);p.add_argument('--seed',type=int);p.add_argument('--stage',type=int,default=1);p.add_argument('--previous',type=Path);p.add_argument('--selection',type=Path);a=p.parse_args();torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    if a.mode=='preflight':preflight(a.out)
    elif a.mode=='select':select(a.input,a.out)
    elif a.mode=='compare':compare(a.input,a.selection,a.out)
    else:
        rate=a.rate
        if a.selection is not None:
            s=json.loads((a.selection/'selection.json').read_text());assert s['source']==lock();rate=next(r['rate'] for r in s['selection'] if (r['width'],r['arm'])==(a.width,a.arm))
        fit(a.data,a.out,a.width,a.arm,rate,a.seed,a.stage,a.previous)
