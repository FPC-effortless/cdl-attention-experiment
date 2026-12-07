"""Evaluate pinned COG or attention weights using their existing next-byte output."""
import argparse, hashlib, json, math, pathlib, re, sys
import torch
p=argparse.ArgumentParser()
p.add_argument('--source',required=True)
p.add_argument('--checkpoint',type=pathlib.Path,required=True)
p.add_argument('--sha256',required=True)
p.add_argument('--arm',choices=('cog','attention'),required=True)
p.add_argument('--panel-sha256',required=True)
p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
p.add_argument('--threads',type=int,default=4)
p.add_argument('--batch',type=int,default=10)
a=p.parse_args()
root=pathlib.Path(__file__).resolve().parent
raw=(root/'pg19-validation-panel.json').read_bytes()
if hashlib.sha256(raw).hexdigest()!=a.panel_sha256: raise ValueError('panel hash')
with a.checkpoint.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest()!=a.sha256: raise ValueError('checkpoint hash')
rows=json.loads(raw)
sys.path.insert(0,a.source)
import tri_parent as tri
torch.set_num_threads(a.threads)
ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
if ck['arm']!=a.arm: raise ValueError('arm')
m=tri.build('17m',('H' if a.arm=='cog' else 'A')*12,9301)
m.load_state_dict(ck['model'],strict=True)
step=ck['step']
del ck
m.to(a.device).eval()
def enc(bs): return torch.tensor([list(v) for v in bs],device=a.device,dtype=torch.long)
arms=('original','unrelated','local')
records=[]
with torch.inference_mode():
    for arm in arms:
        for ix in range(0,len(rows),a.batch):
            sub=rows[ix:ix+a.batch]
            x=enc([r[arm].encode() for r in sub])
            logits,state=m(x,carry=True)
            # For reference loss, fork the same prefill state; keep it intact for greedy decoding.
            # Use a wholly separate teacher-forced forward to avoid mutating any cached state.
            suffixes=[(' '+r['target']).encode() for r in sub]
            width=max(map(len,suffixes))-1
            ys=torch.cat([x,enc([s[:-1].ljust(width,b' ') for s in suffixes])],dim=1)
            ref=m(ys)
            if isinstance(ref,tuple): ref=ref[0]
            ref=ref[:,x.shape[1]-1:].float().log_softmax(-1)
            out=[bytearray() for _ in sub]
            done=[False]*len(sub)
            for _ in range(26):
                nxt=logits[:,-1].argmax(-1,keepdim=True)
                for i,k in enumerate(nxt.flatten().tolist()):
                    if done[i]: continue
                    if k>255: done[i]=True; continue
                    out[i].append(k)
                    b=out[i].lstrip()
                    if b and not re.fullmatch(rb'[A-Za-z]+',b): done[i]=True
                if all(done): break
                logits,state=m(nxt,state=state,carry=True)
            for i,row in enumerate(sub):
                match=re.match(rb'\s*([A-Za-z]+)(?=[^A-Za-z]|$)',out[i])
                exact=bool(match and match.end()<len(out[i]) and match.group(1)==row['target'].encode())
                s=suffixes[i]
                records.append(dict(book_id=row['book_id'],arm=arm,exact=exact,target_bytes=len(s),
                                    target_bits=-sum(float(ref[i,j,v]) for j,v in enumerate(s))/math.log(2)))
        rs=[r for r in records if r['arm']==arm]
        print(a.arm,step,arm,sum(x['exact'] for x in rs),len(rs),sum(x['target_bits'] for x in rs)/sum(x['target_bytes'] for x in rs),flush=True)
(root/(a.arm+'-'+str(step)+'-validation.json')).write_text(json.dumps(dict(checkpoint_sha256=a.sha256,panel_sha256=a.panel_sha256,records=records),indent=2)+'\n')
