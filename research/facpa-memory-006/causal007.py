"""Descriptive retrospective checkpoint audit; no fitting or scientific promotion.
Source validation panel only, already used in the original study (not blind TEST).
Direct answer distance is not proof that COG/local relay cannot carry information.
"""
import argparse, hashlib, json, math, random, re, time
from pathlib import Path
import torch
import torch.nn.functional as F
from datasets import load_dataset
from train import model_for, erase, LAYERS, tensor
REV='7b6d24c440a36b6815f21b70d25016731768db1f'
BINS=[(0,127),(128,255),(256,511),(512,1023),(1024,2047)]
def digest(x): return hashlib.sha256(x).hexdigest()
def dump(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def panel(n):
    ds=load_dataset('rajpurkar/squad',revision=REV,split='validation')
    buckets={f'{lo}-{hi}':[] for lo,hi in BINS}
    for r in ds:
        if not r['answers']['text']:continue
        a=r['answers']['text'][0].encode(); c=r['context'].encode()
        q=('\nQuestion: '+r['question']+'\nAnswer: ').encode()
        if not 2<=len(a)<=96 or len(c)+len(q)+len(a)>2049 or a.lower() in q.lower():continue
        last=c.lower().rfind(a.lower())
        if last<0:continue
        h=len(c)-last-len(a)
        for lo,hi in BINS:
            if lo<=h<=hi:
                buckets[f'{lo}-{hi}'].append(dict(id=r['id'],title=r['title'],c=c,q=q,a=a,h=h,query_gap=h+len(q)))
                break
    out=[]
    for k,rows in buckets.items():
        rows.sort(key=lambda r:digest(('facpa007/'+r['id']).encode()))
        seen=set();chosen=[]
        # One passage per stratum, max 2 questions per article. No answer-aware selection.
        titles={}
        for r in rows:
            key=digest(r['c'])
            if key in seen or titles.get(r['title'],0)>=2:continue
            seen.add(key);titles[r['title']]=titles.get(r['title'],0)+1;chosen.append(dict(r,stratum=k))
            if len(chosen)==n:break
        out.extend(chosen)
    assert len(out)>=100
    return out
def audit(z,y):
    l=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum').item()/math.log(2)
    h=(z.argmax(-1)==y)
    return {'bits':l,'hits':int(h.sum()),'exact':int(h.all()),'bytes':y.numel()}
def predict(m,x,cut,n,intervention):
    if intervention in ('intact','erase_at_cut'):
        _,s=m(x[:,:cut],carry=True)
        if intervention=='erase_at_cut':s=erase(s)
        return m(x[:,cut:-1],s)[:,-n:]
    handles=[]
    for i in LAYERS:
        op=m.blocks[i].op
        if intervention=='no_bank_read':
            handles.append(op.memory_out.register_forward_hook(lambda mod,args,out:torch.zeros_like(out)))
        elif intervention=='local_only':
            handles.append(op.combine_gate.register_forward_hook(lambda mod,args,out:torch.full_like(out,100.)))
        else:raise ValueError(intervention)
    try:return m(x[:,:-1])[:,-n:]
    finally:
        for h in handles:h.remove()
def ci(rows,mode,seed=702):
    groups={}
    for r in rows:groups.setdefault(r['title'],[]).append(r)
    keys=sorted(groups);rng=random.Random(seed)
    def mean(rs):
        return sum((r[mode]['bits']-r['intact']['bits'])/r['intact']['bytes'] for r in rs)/len(rs)
    v=sorted(mean([r for k in rng.choices(keys,k=len(keys)) for r in groups[k]]) for _ in range(2000))
    return [v[50],v[1949]]
def summary(rows,modes):
    res={}
    for mode in modes:
        b=sum(r[mode]['bytes'] for r in rows)
        res[mode]=dict(questions=len(rows),articles=len(set(r['title'] for r in rows)),answer_bytes=b,bpb=sum(r[mode]['bits'] for r in rows)/b,accuracy=sum(r[mode]['hits'] for r in rows)/b,teacher_forced_exact=sum(r[mode]['exact'] for r in rows)/len(rows))
        if mode!='intact':
            res[mode]['delta_bpb']=sum(r[mode]['bits']-r['intact']['bits'] for r in rows)/b
            res[mode]['question_mean_delta_bpb']=sum((r[mode]['bits']-r['intact']['bits'])/r['intact']['bytes'] for r in rows)/len(rows)
            res[mode]['article_cluster_bootstrap_95']=ci(rows,mode)
            res[mode]['exact_lost']=sum(r['intact']['exact'] and not r[mode]['exact'] for r in rows)
            res[mode]['exact_gained']=sum(r[mode]['exact'] and not r['intact']['exact'] for r in rows)
    return res
@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--arm',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--per-bin',type=int,default=40);a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(17)
    a.out.mkdir(parents=True,exist_ok=True)
    # Only the same-repository, checksum-verified artifact of the original trusted trainer is loaded.
    c=torch.load(a.checkpoint,map_location='cpu',weights_only=False);ident=c['identity'];assert ident['arm']==a.arm and ident['seed']==17 and ident['width']==384 and ident['depth']==12
    m=model_for(a.arm,17);m.load_state_dict(c['model'],strict=True);m.eval()
    panel_rows=panel(a.per_bin)
    modes=['intact','erase_at_cut','no_bank_read','local_only'] if a.arm.startswith('facpa') else ['intact','erase_at_cut']
    ids=[{k:r[k] for k in ('id','title','h','query_gap','stratum')} for r in panel_rows]
    dump(a.out/'panel.json',ids)
    dump(a.out/'identity.json',{'checkpoint_identity':ident,'targets':c['consumed'],'steps':c['step'],'checkpoint_sha256':digest(a.checkpoint.read_bytes()),'panel_sha256':digest((a.out/'panel.json').read_bytes()),'modes':modes,'qualification':'NOT_QUALIFIED','scope':'Exploratory fixed-checkpoint audit; unequal training exposures; no fitting'})
    rows=[];start=time.monotonic()
    for i,r in enumerate(panel_rows):
        x=tensor(r['c']+r['q']+r['a'],torch.device('cpu'));n=len(r['a']);cut=len(r['c']);y=x[:,-n:]
        result=ids[i].copy()
        for mode in modes:result[mode]=audit(predict(m,x,cut,n,mode),y)
        rows.append(result)
        with (a.out/'rows.jsonl').open('a') as f:f.write(json.dumps(result,allow_nan=False)+'\n')
        if (i+1)%20==0: print(json.dumps({'arm':a.arm,'evaluated':i+1,'total':len(panel_rows),'seconds':time.monotonic()-start}),flush=True)
    groups={k:[r for r in rows if r['stratum']==k] for k in sorted(set(r['stratum'] for r in rows))}
    groups['out_of_window']=[r for r in rows if r['h']>=128];groups['all']=rows
    out={k:summary(v,modes) for k,v in groups.items() if v}
    dump(a.out/'summary.json',out)
    print(json.dumps({'event':'complete','arm':a.arm,'targets':c['consumed'],'results':out},allow_nan=False),flush=True)
if __name__=='__main__':main()
