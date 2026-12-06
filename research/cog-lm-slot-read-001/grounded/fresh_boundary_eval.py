"""Evaluate frozen real LAMBADA completions without supplying target tokens in generation."""
import argparse, hashlib, io, json, re, zipfile
from pathlib import Path
import torch
import grounded_train as g
import tri_parent as tri
from native_evidence import FOUNDATION, WEIGHTS, WORD

PANEL='4ada5b32fc7bef693728eae89b2af0465528a09926f80cadd9b61c88b66b48d1'
IDS='cf5d3f376603faffcb21540cb580c10b2ae2f720ae06ad4c9a87993e707739b3'
KEYS=('full','foil','local')

def load_panel(path):
    q=json.loads(path.read_text())
    rows=q['rows']
    assert len(rows)==len({r['id'] for r in rows})==256
    assert g.digest(json.dumps(rows,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())==q['meta']['panel_sha256']==PANEL
    assert g.digest(''.join(r['id'] for r in rows).encode())==IDS
    ans=[]
    for row in rows:
        v={k:row['prompts'][k].encode() for k in KEYS}
        assert len(v['full'])==len(v['foil']) and v['full'][-95:]==v['foil'][-95:]==v['local']
        ans.append((row['id'],row['id'],row['target'].encode(),v))
    return ans

@torch.inference_mode()
def native(m, raw, target, device):
    logits,state=m(g.enc([raw],device),carry=True)
    out=bytearray()
    for _ in range(len(target)+1):
        v=logits[:,-1].argmax(-1,keepdim=True)
        b=int(v.item())
        if b>255: break
        out.append(b)
        if not target.startswith(out): break
        logits,state=m(v,state=state,carry=True)
    predicted=bytes(out)
    # Score the reference separately: target bytes do not enter greedy generation.
    ref=m(g.enc([raw+target[:-1]],device))
    if isinstance(ref,tuple):ref=ref[0]
    probs=ref[0,len(raw)-1:len(raw)-1+len(target)].float().log_softmax(-1)
    nll=-sum(float(probs[i,b]) for i,b in enumerate(target))
    return dict(exact=predicted.startswith(target) and not re.match(WORD,predicted[len(target):]),nll_nat=nll,n_bytes=len(target),output_sha256=g.digest(predicted))

def main(a):
    torch.set_num_threads(a.threads)
    pairs=load_panel(a.panel)
    arm=a.arm
    with zipfile.ZipFile(a.weights) as z:
        provenance=json.loads(z.read('PROVENANCE.json'))
        raw=z.read(arm+'-inference.pt')
    assert g.digest(raw)==provenance['export_sha256']
    assert provenance['original_sha256']==a.checkpoint_sha
    ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    assert ck['arm']==arm and ck['step']==a.step
    if a.step==1800:
        assert a.checkpoint_sha==WEIGHTS[arm] and ck['meta']['code']==FOUNDATION
    m=tri.build('17m',('H' if arm=='cog' else 'A')*12,9301)
    m.load_state_dict(ck['model'],strict=True)
    del ck,raw
    m.to(a.device).eval()
    rows=[]
    for i,(cid,_,target,prompts) in enumerate(pairs):
        rows.append(dict(id=cid,scores={k:native(m,prompts[k],target,a.device) for k in KEYS}))
        if i%32==0:print(arm,i+1,len(pairs),flush=True)
    report=dict(arm=arm,step=a.step,checkpoint_sha256=a.checkpoint_sha,panel_sha256=PANEL,ordered_ids_sha256=IDS,n=len(rows),exact={k:sum(r['scores'][k]['exact'] for r in rows) for k in KEYS},bits_per_target_byte={k:sum(r['scores'][k]['nll_nat'] for r in rows)/(sum(r['scores'][k]['n_bytes'] for r in rows)*0.6931471805599453) for k in KEYS},rows=rows)
    g.put(a.out,report)
    print('RESULT',json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--panel',type=Path,default=Path('fresh-boundary-private.json'))
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arm',choices=('cog','attention'),required=True)
    p.add_argument('--step',type=int,default=1800)
    p.add_argument('--checkpoint-sha',required=True)
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    main(p.parse_args())
