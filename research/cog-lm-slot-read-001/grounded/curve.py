"""Matched native-generation learning curves on official SQuAD 1.1."""
import argparse, hashlib, io, json, math, os, random, shutil, statistics, time
from pathlib import Path
import torch
import torch.nn.functional as F
import grounded_train as g
import tri_parent as tri

PINS={'cog':'fe1b3995d2a064f3c4076bc989049ae05718abeaf80b515e7d6a0254bdc9e8b2',
      'attention':'45992aa93c5dc364174471c6990ffd90b8584750bf19e1fc66fed2d053281041'}
SEED=9751
B=4
CUTS=(0,240,960,2522)
ARMS=('cog','attention')
OLD='22a1b18be359eb36c0bb26397ebf6a5f02530ded6e765ac7cb42844df3c5d64b'
def emit(*a): print(*a,flush=True)
def capture(tag):
    import hashlib, os
    from pathlib import Path
    b=Path(os.environ['COG_CURVE_PERSIST_INPUT']).read_bytes()
    return hashlib.sha256(b).hexdigest(),b
def persist(path,slot,tag,read=False):
    import marimo
    if not read: os.environ['COG_CURVE_PERSIST_INPUT']=str(path)
    try: h,b=marimo.persistent_cache(save_path=str(slot),method='pickle')(capture)(tag)
    finally: os.environ.pop('COG_CURVE_PERSIST_INPUT',None)
    if g.digest(b)!=h or (not read and g.sha(path)!=h): raise ValueError('Persistent checksum mismatch')
    return h,b
def admit(src):
    g.fetch(src)
    train=g.panel(src/'train-v1.1.json')
    dev=sorted(g.panel(src/'dev-v1.1.json'),key=lambda r:g.digest(r['id'].encode()))
    assert (len(train),len(dev))==(10091,1054)
    for key in ('id','article','doc'):
        assert not ({r[key] for r in train}&{r[key] for r in dev})
    def dh(a):return g.digest(''.join(r['id'] for r in a).encode())
    assert dh(dev[:192])==OLD
    draw=list(range(len(train)));random.Random(SEED).shuffle(draw)
    draw=draw[:CUTS[-1]*B]
    assert len(set(draw))==len(draw)
    return train,dev,draw,dict(protocol='COG-QA-CURVE-001',seed=SEED,milestones=CUTS,batch=B,draw_sha256=g.digest(json.dumps(draw).encode()),development=OLD,remaining_dev=dh(dev[192:]),data={k:v[1] for k,v in g.SOURCES.items()},parents=PINS,code=g.sha(Path(__file__)))
def model(arm,parents,device):
    p=parents/(arm+'-1200.pt')
    raw=g.sha(p)
    o=torch.load(p,map_location='cpu',weights_only=True)
    if raw!=PINS[arm]:
        from bootstrap import FINGERPRINTS,fingerprint
        assert fingerprint(o)==FINGERPRINTS[arm],str(p)
        emit('CURVE_EQUIVALENT_PARENT',arm,raw,FINGERPRINTS[arm])
    assert o['seed']==9301 and o['steps']==1200 and o['arm']==('native' if arm=='cog' else arm)
    m=tri.build('17m',('H' if arm=='cog' else 'A')*12,9301)
    m.load_state_dict(o['model'],strict=True)
    return m.to(device)
def train_one(m,opt,rows,device,step):
    raw,labels=zip(*(g.item(r) for r in rows))
    x=g.enc(raw,device)
    y=torch.tensor(labels,device=device,dtype=torch.long)
    opt.param_groups[0]['lr']=2e-4*min(step/20,1)*(.2+.8*(1+math.cos(math.pi*max(0,step-20)/(CUTS[-1]-20)))/2)
    opt.zero_grad(set_to_none=True)
    z=m(x)
    loss=F.cross_entropy(z.flatten(0,1),y.flatten())
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
    opt.step()
    return loss.detach().item(),grad.item()
def answer_eval(m,rows,device,extra):
    m.eval()
    good=g.evaluate(m,rows,device)
    ret={'supplied':good}
    if extra:
        # g.evaluate changes only the evidence; no answer is used in free decoding.
        ret.update({k:g.evaluate(m,rows,device,k) for k in ('none','unrelated')})
    return ret
def run(a):
    src=Path(__file__).resolve().parent
    train,dev,draw,meta=admit(src)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high' if a.device=='cuda' else 'highest')
    if a.device=='cuda' and not a.cache:raise ValueError('Persistent cache required on CUDA')
    a.out.mkdir(parents=True,exist_ok=True)
    emit('CURVE_PROTOCOL',json.dumps(meta),torch.__version__,a.device)
    for goal in ((0,) if a.baseline else (1,) if a.smoke else CUTS):
      for arm in ARMS:
        p=a.out/arm;p.mkdir(exist_ok=True)
        filename=p/f'curve-{goal}.json'
        slot=(a.cache/arm/str(goal)) if a.cache else None
        if slot and slot.exists():
            # Restore even when the disposable JSON survived: a receipt alone is not optimizer state.
            try: hh,bb=persist(None,slot,f'{arm}:{goal}',read=True)
            except FileNotFoundError: pass
            else:
                reset=torch.load(io.BytesIO(bb),map_location='cpu',weights_only=True)
                assert reset['meta']==meta and reset['step']==goal and reset['arm']==arm
                g.put(filename,reset['receipt'])
                emit('CURVE_RECOVERED',arm,goal,hh)
                continue
        m=model(arm,a.parents,a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=2e-4,betas=(.9,.95),weight_decay=.01,fused=a.device=='cuda')
        start=0
        if slot and goal:
            for prev in sorted((int(q.name) for q in slot.parent.glob('*') if q.name.isdigit() and 0<int(q.name)<goal),reverse=True):
                try: h,b=persist(None,slot.parent/str(prev),f'{arm}:{prev}',read=True)
                except FileNotFoundError:continue
                s=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
                assert s['meta']==meta and s['step']==prev and s['arm']==arm
                m.load_state_dict(s['model'],strict=True);opt.load_state_dict(s['optimizer'])
                start=prev;del s,b;break
        m.train();t=time.monotonic();losses=[]
        for step in range(start+1,goal+1):
            loss,grad=train_one(m,opt,[train[i] for i in draw[(step-1)*B:step*B]],a.device,step)
            losses.append(loss)
            if step==1 or step%120==0:emit('CURVE_STEP',arm,step,loss,grad)
            if slot and step%120==0 and step<goal:
                f=p/'rolling.tmp'
                torch.save(dict(meta=meta,arm=arm,step=step,model=m.state_dict(),optimizer=opt.state_dict()),f)
                rolling=slot.parent/str(step)
                h,_=persist(f,rolling,f'{arm}:{step}');f.unlink();del _
                prev=[q for q in slot.parent.iterdir() if q.name.isdigit() and int(q.name) not in CUTS and int(q.name)<step]
                for old in sorted(prev,key=lambda q:int(q.name))[:-1]:shutil.rmtree(old)
                emit('CURVE_ROLLING',arm,step,h)
        loop_seconds=time.monotonic()-t
        panel=dev[:8] if a.smoke else dev[:192]
        scores=answer_eval(m,panel,a.device,not a.smoke)
        if goal==CUTS[-1]:scores['remaining_dev']=g.evaluate(m,dev[192:],a.device)
        r=dict(meta=meta,arm=arm,step=goal,from_step=start,train_seconds=loop_seconds,mean_train_loss=statistics.mean(losses) if losses else None,params=tri.count(m),measures=scores,execution=str(torch.__version__),device=torch.cuda.get_device_name() if a.device=='cuda' else 'CPU',smoke=a.smoke)
        # Persist the verified optimizer/model and corresponding receipt together before declaring completion.
        if slot:
            f=p/'snapshot.tmp';torch.save(dict(meta=meta,arm=arm,step=goal,model=m.state_dict(),optimizer=opt.state_dict(),receipt=r),f)
            h,_=persist(f,slot,f'{arm}:{goal}');f.unlink();del _
            emit('CURVE_PERSISTED',arm,goal,h)
        g.put(filename,r)
        emit('CURVE_EVAL',arm,goal,json.dumps({k:(v['exact'],v['n'],v['f1']) for k,v in scores.items()}))
        del m,opt
    emit('CURVE_DONE')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('parents',type=Path);p.add_argument('out',type=Path);p.add_argument('--cache',type=Path)
    p.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    q=p.add_mutually_exclusive_group();q.add_argument('--baseline',action='store_true');q.add_argument('--smoke',action='store_true')
    run(p.parse_args())
