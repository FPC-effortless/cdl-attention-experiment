import os, hashlib, json, time, statistics, itertools, pathlib
import numpy as np
import torch
from safetensors.torch import load_file
from experiment import Thinking, make, SHA, maps, nonlinear, trainids, held, universe
P=pathlib.Path(__file__).resolve().parent
panels=json.loads((P/'panels.json').read_text()); lock=json.loads((P/'LOCK.json').read_text()); assert all(SHA(P/k)==v for k,v in lock.items())
torch.set_num_threads(1);torch.set_num_interop_threads(1)
# Independent recount from raw bytes: decode support and queries; target validation uses stored table and separately checks oracle identifiability within the declared universe.
base={}; verified=0
for panel,d in panels.items():
    oracle=0; simple=0; simple_ans=0
    for xx,yy,rec in zip(d['x'],d['y'],d['records']):
        aa=[];bb=[];tab=rec['table']; q=[]
        for raw,y in zip(xx,yy):
            st=bytes(raw).decode('ascii');parts=st[:18].split(';')[:-1]; observed={int(p[0]):ord(p[1])-65 for p in parts}; qq=int(st[19]);q.append(qq)
            assert len(observed)==6 and all(tab[k]==v for k,v in observed.items());assert y==tab[qq]+65
            if panel=='lookup':assert qq in observed; aa.append(observed[qq]+65);bb.append(observed[qq]+65)
            else:
                assert qq not in observed; rules=universe if panel=='nonlinear' else maps
                candidates=[r for r in rules if all(r[k]==v for k,v in observed.items())]
                assert candidates and all(r[qq]==y-65 for r in candidates);aa.append(int(candidates[0][qq])+65)
                missing_keys=sorted(set(range(8))-set(observed));missing_vals=sorted(set(range(8))-set(observed.values()));bb.append(missing_vals[missing_keys.index(qq)]+65)
            verified+=1
        oracle+=aa==yy;simple+=bb==yy;simple_ans+=sum(a==b for a,b in zip(bb,yy))
    base[panel]={'oracle_pairs':oracle,'simple_pairs':simple,'simple_answers':simple_ans}
receipts=[];total=0;diag={};groups={}
for f in sorted((P/'runs').glob('*/receipt.json')):
    r=json.loads(f.read_text());name=f.parent.name;pred=json.loads((f.parent/'predictions.json').read_text());assert SHA(f.parent/'weights.safetensors')==r['checkpoint_sha'];assert SHA(f.parent/'resume.pt')==r['resume_sha']; assert r['source_lock_sha']==SHA(P/'LOCK.json')
    for panel,d in panels.items():
        y=np.array(d['y']); met=r['metrics'][panel]
        for step in ['0','1','2','4','8']:
            p=np.array(pred[panel][step]);g=p==y;assert int(g.sum())==met[step]['answers'];assert int(g.all(1).sum())==met[step]['pairs'];assert int((p[:,0]!=p[:,1]).sum())==met[step]['changed_query'];total+=p.size
        swap=np.array(pred[panel]['swapped']);er=np.array(pred[panel]['erased']);alt=((y-65)^1)+65; g=(swap==alt)&(np.array(pred[panel]['4'])==y); c=met['counterfactual'];assert int(g.sum())==c['both_answers'] and int(g.all(1).sum())==c['both_pairs'];assert int((swap==alt).sum())==c['swapped_answers'] and int((er==y).sum())==c['erased_answers'];total+=swap.size+er.size
    model=Thinking(make(r['kind'],r['alpha']));model.load_state_dict(load_file(str(f.parent/'weights.safetensors')),strict=True);model.eval()
    x=torch.tensor(panels['lookup']['x'][:64]).flatten(0,1); alt=x.clone();alt[:,1:18:3]=((alt[:,1:18:3]-65)^1)+65
    with torch.inference_mode():
        h,_,ax=model.m.local(x,model.m.core.emb);role=ax[0].argmax(-1);u=model.m.core.blocks[0].norm(h);_,_,_=ax
        _,s,_=model.m(x,features=True);_,sa,_=model.m(alt,features=True)
        z=model(x,(0,4));za=model(alt,(0,4));probs=lambda v:v.softmax(-1)
        diag[name]={'background_role_fraction':float((role[:,:18]==0).float().mean()),'protected_role_fraction':float((role[:,:18]==1).float().mean()),'state_bytes':sum(t.numel()*t.element_size() for t in (s[0][0][0],s[0][0][1],s[0][1][0],s[0][1][1],s[1])+tuple(t for pair in (s[2] if len(s)>2 else []) for t in pair))//len(x),'context_bank_diff_l2':float((s[0][0][1]-sa[0][0][1]).flatten(1).norm(dim=1).mean()),'context_tv_0':float((probs(z[0])-probs(za[0])).abs().sum(-1).mean()/2),'context_tv_4':float((probs(z[4])-probs(za[4])).abs().sum(-1).mean()/2)}
        if r['objective']=='joint' and r['alpha']==2:
            b=x[:1];times={}
            for steps in [(0,),(4,)]:
                for _ in range(10):model(b,steps)
                samples=[]
                for _ in range(31):
                    t=time.perf_counter();model(b,steps);samples.append((time.perf_counter()-t)*1000)
                times[str(steps[0])]=statistics.median(samples)
            diag[name]['batch1_ms_median']=times
    receipts.append(r)
    key=f"{r['kind']}-a{r['alpha']}-{r['objective']}";groups.setdefault(key,[]).append(r)
summary={}
for key,v in groups.items():
    s={k:{step:{m:sum(a['metrics'][k][step][m] for a in v) for m in ['answers','pairs','changed_query']} for step in ['0','1','2','4','8']} for k in panels};summary[key]={'fits':len(v),'params':v[0]['params'],'training_seconds_mean':statistics.mean(a['train_sec'] for a in v),'panels':s,'counterfactual_pairs':sum(a['metrics'][k]['counterfactual']['both_pairs'] for a in v for k in panels),'exact_prompt_overlap':{k:sum(a['overlap'][k] for a in v) for k in panels}}
assert len(receipts)==18
result={'runs':len(receipts),'prediction_records_recounted':total,'target_bytes_verified':verified,'baseline':base,'summary':summary,'state_diagnostics':diag}
(P/'AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
print('verified',total,'targets',verified,'baseline',base)
for key,v in sorted(summary.items()):
 d=[diag[n] for n in diag if n.startswith(key+'-')]; print(key, 'lookup pairs 0/4',v['panels']['lookup']['0']['pairs'],v['panels']['lookup']['4']['pairs'],'held pairs 0/4',v['panels']['held']['0']['pairs'],v['panels']['held']['4']['pairs'],'held ans 0/4',v['panels']['held']['0']['answers'],v['panels']['held']['4']['answers'],'role',round(statistics.mean(a['background_role_fraction'] for a in d),4),'TV',round(statistics.mean(a['context_tv_0'] for a in d),5),round(statistics.mean(a['context_tv_4'] for a in d),5),'state bytes',d[0]['state_bytes'],'time', [a.get('batch1_ms_median') for a in d if 'batch1_ms_median' in a])
