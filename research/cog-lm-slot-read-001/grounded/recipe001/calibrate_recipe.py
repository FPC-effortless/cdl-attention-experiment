"""Short recipe calibration, never an architecture qualification or final TEST."""
import argparse,copy,hashlib,json,math,random,time,statistics
from pathlib import Path
import torch
import torch.nn.functional as F
from chunk_parity import ARMS,DATA,MODEL,NATIVE,implementation,sha,tri
DEV='002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca'
ATT='a7a0a3245698a1d79849c20087f3028c3bcbf59d712135b7a466249936e7fd49'
SEED=90317
T=768
MICRO=8
BUDGET=16.0
GRID=[(2e-5,1),(4e-5,1),(8e-5,1),(2e-5,2),(4e-5,2),(8e-5,2)]
MILESTONES=(48,96)
def main():
    p=argparse.ArgumentParser()
    for k in ('wiki','dev','parents','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    assert (sha(a.wiki),sha(a.dev))==(DATA,DEV)
    states={}
    for kind,digest in [('cog',MODEL),('attention',ATT)]:
        src=a.parents/(kind+'-2400.pt')
        assert sha(src)==digest
        w=torch.load(src,weights_only=True,map_location='cpu')
        assert (w['arm'],w['step'])==(kind,2400)
        assert {int(s['step']) for s in w['optimizer']['state'].values()}=={4200}
        states[kind]=w
    print('RECIPE_INPUTS_VERIFIED',flush=True)
    rng=random.Random(SEED)
    pool=[];eligible=0
    with a.wiki.open() as fd:
        for l in fd:
            q=json.loads(l);b=q['text'].encode()
            if len(b)<=T:continue
            eligible+=1
            k=len(pool) if len(pool)<4096 else rng.randrange(eligible)
            if k<4096:
                v=(str(q['id']),b)
                if k==len(pool):pool.append(v)
                else:pool[k]=v
    draw=[];seen=set()
    while len(draw)<2048*MICRO:
        i=rng.randrange(len(pool));j=rng.randrange(len(pool[i][1])-T)
        if (i,j) not in seen:
            seen.add((i,j));draw.append((i,j))
    def hash_prefix(n):
        return hashlib.sha256(json.dumps([(pool[i][0],j) for i,j in draw[:n*MICRO]],separators=(',',':')).encode()).hexdigest()
    dev=[]
    with a.dev.open() as fd:
        for l in fd:
            q=json.loads(l);b=q['text'].encode()
            if len(b)>T: dev.append((str(q['id']),b[:T+1]))
    assert len(dev)==60
    dev.sort(key=lambda p:hashlib.sha256(('recipe-001:'+p[0]).encode()).digest())
    folds=[dev[:40],dev[40:]]
    def encode(rows):
        return torch.tensor([list(bs) for bs in rows],dtype=torch.long,device='cuda')
    panels=[[encode([x[1] for x in fold[j:j+4]]) for j in range(0,len(fold),4)] for fold in folds]
    def fit_model(arm,lr):
        w=states[arm]
        m=tri.build('17m',('H' if arm=='cog' else 'A')*12,9301)
        m.load_state_dict(w['model'],strict=True);m.cuda()
        o=torch.optim.AdamW(m.parameters(),lr=lr,fused=True)
        o.load_state_dict(copy.deepcopy(w['optimizer']))
        for g in o.param_groups:g.update(lr=lr,fused=True,foreach=False)
        return m,o
    def evaluate(m,which):
        was=m.training;m.eval()
        all=[]
        with torch.inference_mode():
            for x in panels[which]:
                z=m(x[:,:-1]);n=F.cross_entropy(z.flatten(0,1),x[:,1:].reshape(-1),reduction='none')
                all.extend(q/math.log(2) for q in n.reshape(len(x),T).mean(1).cpu().tolist())
        m.train(was)
        return dict(n=len(all),bpb=statistics.mean(all),rows=all)
    def train_batch(i):
        return encode([pool[j][1][k:k+T+1] for j,k in draw[i*MICRO:(i+1)*MICRO]])
    order=[(arm,*cfg) for i,cfg in enumerate(GRID) for arm in (('cog','attention') if i%2==0 else ('attention','cog'))]
    proto=dict(name='COG-LM-RECIPE-001',device=torch.cuda.get_device_name(),pytorch=str(torch.__version__),precision='high FP32',
                seed=SEED,context=T,micro_batch=MICRO,grid=GRID,order=order,cap_s=BUDGET,milestones=MILESTONES,
                pins={'wiki':DATA,'dev':DEV,'cog':MODEL,'attention':ATT},whole_draw=hash_prefix(2048),
                dev_ids_sha=hashlib.sha256(json.dumps([[x[0] for x in fold] for fold in folds]).encode()).hexdigest(),
                endpoints='rank by 40-article dev BPB at equal synchronized step-time caps; reserve 20 guard articles until selection; compare matched targets separately')
    r=dict(protocol=proto,baseline={},trials=[],winners={})
    def save():
        tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(a.out)
    print('RECIPE_PROTOCOL',json.dumps(proto,separators=(',',':')),flush=True)
    for arm in ('cog','attention'):
        m,opt=fit_model(arm,4e-5)
        with implementation(ARMS['combined'] if arm=='cog' else NATIVE):
            r['baseline'][arm]=evaluate(m,0)
        del opt,m
    for idx,(arm,lr,acc) in enumerate(order):
        m,opt=fit_model(arm,lr);m.train()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        ticks=[];points={};n=0;spent=0.;updates=0
        path=a.out.parent/f'private-best-{arm}.pt'
        with implementation(ARMS['combined'] if arm=='cog' else NATIVE):
            while spent<BUDGET and n+acc<=2048:
                begin=time.perf_counter()
                opt.zero_grad(set_to_none=True)
                block=[]
                for _ in range(acc):
                    x=train_batch(n);n+=1
                    logits=m(x[:,:-1])
                    loss=F.cross_entropy(logits.flatten(0,1),x[:,1:].reshape(-1))
                    (loss/acc).backward()
                    block.append(loss.detach())
                g=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                opt.step()
                torch.cuda.synchronize()
                dt=time.perf_counter()-begin;spent+=dt;updates+=1
                ticks.append([n,dt,float(torch.stack(block).mean()),float(g)])
                if n in MILESTONES:
                    points[n]=evaluate(m,0)
            endpoint=evaluate(m,0)
            old=r['winners'].get(arm)
            if old is None or endpoint['bpb']<old['bpb']:
                r['winners'][arm]=dict(trial=idx,bpb=endpoint['bpb'])
                torch.save(m.state_dict(),path)
        rec=dict(trial=idx,arm=arm,lr=lr,effective_batch=acc*MICRO,micro_batches=n,optimizer_updates=updates,
                 byte_targets=n*T*MICRO,seconds=spent,open_batch_overshoot_s=spent-BUDGET,
                 peak_allocated=torch.cuda.max_memory_allocated(),draw=hash_prefix(n),milestones=points,
                 endpoint=endpoint,step_trace=ticks)
        r['trials'].append(rec);save();del opt,m
        print('RECIPE_TRIAL',idx,arm,lr,acc*MICRO,n,round(spent,5),round(endpoint['bpb'],7),flush=True)
    for arm in ('cog','attention'):
        m,opt=fit_model(arm,4e-5)
        path=a.out.parent/f'private-best-{arm}.pt'
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        with implementation(ARMS['combined'] if arm=='cog' else NATIVE):
            guard=evaluate(m,1)
            m.load_state_dict(states[arm]['model'],strict=True)
            guard_base=evaluate(m,1)
        r['winners'][arm].update(guard=guard,guard_baseline=guard_base);path.unlink()
        del m,opt
    save();print('RECIPE_COMPLETE',flush=True)
if __name__=='__main__':main()
