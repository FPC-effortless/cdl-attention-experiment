"""COG-LM-WHOLE-PASSAGES-001: exact optimizer resume, genuine long passages."""
import argparse,io,json,math,statistics,time
from pathlib import Path
import torch
import torch.nn.functional as F
import curve as c
import foundation as f
import foundation_next as prev
import grounded_train as g
import tri_parent as tri
import whole_passages_data as d
from fresh_boundary_eval import native

PINS={'cog':'758d943e6d680c5e40eba424c1308a6869c216c840d20a47c6e096d8e346e839','attention':'a7a0a3245698a1d79849c20087f3028c3bcbf59d712135b7a466249936e7fd49'}
ARMS=('cog','attention')
LABEL='COG-LM-WHOLE-PASSAGES-001'

def measure(m,panel,device):
    m.eval();rows=[]
    for row in panel:
        scores={k:native(m,raw.encode(),row['target'].encode(),device) for k,raw in row['prompts'].items()}
        rows.append(dict(id=row['id'],scores=scores))
    keys=('full','foil','local')
    exact={k:sum(v['scores'][k]['exact'] for v in rows) for k in keys}
    bpb={k:sum(v['scores'][k]['nll_nat'] for v in rows)/(math.log(2)*sum(v['scores'][k]['n_bytes'] for v in rows)) for k in keys}
    qualifies=(len(rows)==64 and exact['full']>=8 and min(exact['full']-exact[x] for x in ('foil','local'))>=6)
    return rows,dict(exact=exact,target_bpb=bpb,qualifies=qualifies,n=len(rows))

def run(a):
    torch.set_num_threads(2)
    assert a.device=='cpu' if a.smoke else a.device=='cuda' and torch.cuda.is_available()
    a.out.mkdir(parents=True,exist_ok=True)
    mfest=json.loads(a.manifest.read_bytes());assert mfest['protocol']==LABEL
    panel=json.loads(a.panel.read_bytes());assert d.h(d.jd(panel))==mfest['panel_sha256'] and len(panel)==mfest['n']==64
    wiki=a.packed/'train.jsonl';olddev=a.packed/'dev.jsonl'
    assert d.sha(wiki)==d.WIKI_TRAIN and d.sha(olddev)==d.WIKI_DEV and d.sha(a.dwie)==mfest['dwie_sha256']
    pool=[x for x in d.docs(wiki) if len(x[1])>f.L]
    old=prev.next_draw(pool);assert prev.hash_draw(old)=='e70942ac329ad1c3af85f3c5877a7100c32f6005a26321baf9f8f3e8acc8fea1'
    blocked=set(old)|set(f.batches(pool));pool+=d.docs(a.dwie)
    excluded=set(mfest['excluded_ids'])
    draw,bank=d.make_draw([(k,b'' if k in excluded else b) for k,b in pool],blocked)
    assert prev.hash_draw(draw)==mfest['draw_sha256'] and bank==mfest['named_pool']
    for arm in ARMS:
        assert d.sha(a.parents/f'{arm}-2400.pt')==PINS[arm]
    meta=dict(protocol=LABEL,source=d.sha(Path(__file__)),data_code=d.sha(Path(d.__file__)),manifest=d.sha(a.manifest),parents=PINS,draw=mfest['draw_sha256'],panel=mfest['panel_sha256'],plan=list(d.PLAN),batch=d.B,window=d.L,optimizer='exact existing AdamW; 4e-5 to 2e-5 cosine')
    c.emit('WHOLE_PROTOCOL',json.dumps(meta),torch.__version__,a.device)
    torch.set_float32_matmul_precision('high' if a.device=='cuda' else 'highest')
    for limit in ((1,) if a.smoke else (0,)+d.PLAN):
        for arm in ARMS:
            receipt=a.cache/'receipts'/arm/str(limit)
            dest=a.out/f'{arm}-{limit}.json'
            if not a.smoke and receipt.is_dir():
                try:
                    _,bb=c.persist(None,receipt,f'whole:receipt:{arm}:{limit}',read=True)
                    r=json.loads(bb);assert r['meta']==meta and (r['arm'],r['step'])==(arm,limit)
                    g.put(dest,r);continue
                except FileNotFoundError:pass
            state=f.state(a.cache,arm) if not a.smoke else None
            if state:
                assert state['meta']==meta and state['step']<=limit
                start=state['step']
            else:
                state=torch.load(a.parents/f'{arm}-2400.pt',weights_only=True,map_location='cpu')
                assert state['arm']==arm and state['step']==2400 and state['meta']['protocol']=='COG-LM-FOUNDATION-002'
                start=0
            m=tri.build('17m',('H' if arm=='cog' else 'A')*12,9301).to(a.device)
            m.load_state_dict(state['model'],strict=True)
            opt=torch.optim.AdamW(m.parameters(),lr=4e-5,betas=(.9,.95),weight_decay=.01,fused=a.device=='cuda')
            opt.load_state_dict(state['optimizer'])
            for group in opt.param_groups:group['fused']=a.device=='cuda'
            assert {int(v['step'].item()) for v in opt.state.values()}=={4200+start}
            del state
            m.train();losses=[];t=time.monotonic()
            for step in range(start+1,limit+1):
                xs=[pool[i][1][j:j+d.L+1] for i,j in draw[(step-1)*d.B:step*d.B]]
                assert len(xs)==d.B and all(len(x)==d.L+1 for x in xs)
                x=g.enc(xs,a.device)
                opt.param_groups[0]['lr']=2e-5*(1+(1+math.cos(math.pi*(step-1)/(d.PLAN[-1]-1)))/2)
                opt.zero_grad(set_to_none=True)
                z=m(x[:,:-1])
                loss=F.cross_entropy(z.flatten(0,1),x[:,1:].reshape(-1))
                loss.backward();grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                opt.step();losses.append(loss.item())
                if step==1 or step%60==0:c.emit('WHOLE_STEP',arm,step,loss.item(),grad.item())
                if not a.smoke and step%120==0 and step<limit:
                    hh=f.save_state(a.out,a.cache,arm,step,meta,m,opt);c.emit('WHOLE_ROLL',arm,step,hh)
            sec=time.monotonic()-t
            sha=PINS[arm] if limit==0 else None
            if not a.smoke and limit:
                if start==limit:sha,_=c.persist(None,a.cache/'weights'/arm/str(limit),f'foundation:{arm}:{limit}',read=True)
                else:sha=f.save_state(a.out,a.cache,arm,limit,meta,m,opt)
            rows,summ=measure(m,panel[:2] if a.smoke else panel,a.device)
            wiki_panel=f.docs(olddev)
            wrows=f.measure(m,wiki_panel[:4] if a.smoke else wiki_panel,a.device)
            summ['wiki_dev_bpb']=statistics.mean(r['bpb'] for r in wrows)
            rec=dict(meta=meta,arm=arm,step=limit,from_step=start,checkpoint_sha256=sha,training_seconds_this_segment=sec,params=f.num_params(m),device=torch.cuda.get_device_name() if a.device=='cuda' else 'cpu',optimizer_step=4200+limit,mean_train_loss=statistics.mean(losses) if losses else None,summary=summ,rows=rows,wiki_dev=wrows)
            g.put(dest,rec)
            if not a.smoke:c.persist(dest,receipt,f'whole:receipt:{arm}:{limit}')
            c.emit('WHOLE_EVAL',arm,limit,sha,json.dumps(summ))
            del m,opt
    c.emit('WHOLE_DONE')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('dwie','panel','manifest','packed','parents','out','cache'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
