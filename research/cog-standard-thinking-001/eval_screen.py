import hashlib,json,collections,time,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
from model import NativeLM,count
from contextual_cog import ContextCOG
from torch.nn.functional import log_softmax
P=Path(__file__).parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
locked=json.loads((P/'PREBENCHMARK.json').read_text());assert all(sha(P/k)==v for k,v in locked['files'].items())
torch.set_num_threads(4);torch.set_num_interop_threads(1)
rows=json.loads((P/'panel.json').read_text());digits=torch.tensor(list(range(49,57)))
@torch.inference_mode()
def infer(m,field):
    groups=collections.defaultdict(list);out={}
    for i,r in enumerate(rows):groups[len(r[field].encode('utf8'))].append(i)
    for size,inds in groups.items():
        for j in range(0,len(inds),32):
            ids=inds[j:j+32];x=torch.tensor([list(rows[i][field].encode('utf8')) for i in ids]);z=m(x)[:,-1].float();lp=log_softmax(z,-1);best=z.argmax(-1);restr=digits[z[:,digits].argmax(-1)]
            for k,i in enumerate(ids):
                y=rows[i]['target'];out[i]={'argmax':int(best[k]),'digit_argmax':int(restr[k]),'target_logp':float(lp[k,y]),'target_rank':int((z[k]>z[k,y]).sum())+1}
    return out

def summarize(preds):
    by=collections.defaultdict(list)
    for p in preds:by[p['family']].append(p)
    s={}
    for field in ['argmax','digit_argmax']:
        exact=lambda p:p[field]==p['target']
        s[field]={'correct':sum(exact(p) for p in preds),'total':len(preds),'strict_family':sum(all(exact(p) for p in v) for v in by.values()),'families':len(by),'pre_pair':sum(all(exact(p) for p in v[:2]) for v in by.values()),'post_pair':sum(all(exact(p) for p in v[2:]) for v in by.values()),'correct_revision_A':sum(exact(v[0]) and exact(v[2]) for v in by.values()),'correct_unchanged_B':sum(exact(v[1]) and exact(v[3]) for v in by.values()),'changed_A_prediction':sum(v[0][field]!=v[2][field] for v in by.values()),'owner_switch_pre':sum(v[0][field]!=v[1][field] for v in by.values()),'owner_switch_post':sum(v[2][field]!=v[3][field] for v in by.values()),'query_only_correct':sum(p['query_only_result'][field]==p['target'] for p in preds)}
    s['strata']={f'{style}-{length}':{'full':sum(p['argmax']==p['target'] for p in preds if p['style']==style and p['long']==length),'restricted':sum(p['digit_argmax']==p['target'] for p in preds if p['style']==style and p['long']==length),'n':sum(p['style']==style and p['long']==length for p in preds)} for style in ['plain','compact'] for length in [False,True]}
    return s
for arm in sys.argv[1:]:
    folder=P/'weights'/arm;r=json.loads((folder/'model_receipt.json').read_text());kind=arm.removeprefix('REPAIR009-');m=NativeLM(kind) if kind in ('HH','U','A0') else ContextCOG(kind);m.load_state_dict(load_file(str(folder/'model.safetensors')),strict=True);assert count(m)==r['parameters'];assert sha(folder/'model.safetensors')==r['sha256'];m.eval();t=time.perf_counter();p=infer(m,'prompt');q=infer(m,'query_only');preds=[{**r,**p[i],'query_only_result':q[i]} for i,r in enumerate(rows)];res={'arm':arm,'checkpoint_sha256':sha(folder/'model.safetensors'),'parameters':count(m),'panel_sha256':sha(P/'panel.json'),'seconds':time.perf_counter()-t,'metrics':summarize(preds),'predictions':preds};(P/f'{arm}-screen.json').write_text(json.dumps(res,indent=2)+'\n');print(arm,res['metrics'],round(res['seconds'],2),flush=True)
