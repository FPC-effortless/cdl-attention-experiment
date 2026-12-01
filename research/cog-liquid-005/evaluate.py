"""Independent checkpoint evaluation, fixed held-out prompts and context ablation."""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from reference.model import Config, Model
root=Path(__file__).resolve().parent

def byte_decoder():
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256));cs=bs.copy();n=0
    for b in range(256):
        if b not in bs:bs.append(b);cs.append(256+n);n+=1
    return {chr(c):b for b,c in zip(bs,cs)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=2);p.add_argument('--threads',type=int,default=2);p.add_argument('--batches',type=int,default=128);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    valid=np.fromfile(root/'corpus'/'valid.bin',dtype='<u2').astype(np.int64);tj=json.loads((root/'corpus'/'tokenizer.json').read_text());vocab={v:k for k,v in tj['model']['vocab'].items()};dec=byte_decoder();eos=1
    def decode(ids):return bytes(dec[c] for i in ids if i not in (0,1) for c in vocab[int(i)]).decode('utf8',errors='replace')
    docs=[];start=0
    for end in np.flatnonzero(valid==eos):
        if end-start>=160:docs.append((int(start),int(end)))
        start=int(end)+1
    panel=[docs[i] for i in np.linspace(0,len(docs)-1,32,dtype=int)];genpanel=panel[::2]
    prompts=torch.tensor(np.stack([valid[s:s+24] for s,e in genpanel]));reference=[decode(valid[s+24:s+88]) for s,e in genpanel]
    long=torch.tensor(np.stack([valid[s:s+160] for s,e in panel]));short=long[:,112:]
    runs=sorted((root/'runs').glob('nano-*'))[a.shard::a.shards];out=root/f'eval_{a.shard}.jsonl';assert not out.exists()
    for d in runs:
        tick=time.monotonic();ck=torch.load(d/'checkpoint.pt',map_location='cpu',weights_only=True);i=ck['identity'];assert ck['step']==4150;m=Model(Config(**i['config'])).eval();m.load_state_dict(ck['model'],strict=True);del ck
        with torch.inference_mode():
            total=0.;top1=0;top5=0
            for block in np.linspace(0,127,a.batches,dtype=int):
                off=int(block)*8*256;z=torch.from_numpy(np.stack([valid[off+j*256:off+(j+1)*256+1] for j in range(8)]));x,y=z[:,:-1],z[:,1:];l=m(x);total+=F.cross_entropy(l.flatten(0,1),y.flatten()).item();top1+=(l.argmax(-1)==y).sum().item();top5+=(l.topk(5,dim=-1).indices==y[...,None]).any(-1).sum().item()
            nll=total/a.batches;losses=[]
            for ctx in (long,short):
                parts=[]
                for chunk in ctx.split(8):
                    l=m(chunk[:,:-1]);z=l[:,-32:];y=chunk[:,-32:];parts.extend(F.cross_entropy(z.reshape(-1,4096),y.reshape(-1),reduction='none').reshape(-1,32).mean(-1).tolist())
                losses.append(parts)
            l,state=m(prompts,carry=True);generated=[[] for _ in genpanel];ended=[False]*len(genpanel)
            for step in range(64):
                nxt=l[:,-1].argmax(-1,keepdim=True)
                for j,v in enumerate(nxt[:,0].tolist()):
                    if not ended[j]:
                        if v==eos:ended[j]=True
                        else:generated[j].append(v)
                if all(ended):break
                l,state=m(nxt,state,carry=True)
            samples=[]
            for j,(s,e) in enumerate(genpanel):
                ids=generated[j];grams=[tuple(ids[k:k+4]) for k in range(len(ids)-3)];rep=(1-len(set(grams))/len(grams)) if grams else None
                samples.append(dict(doc_offset=s,prompt=decode(prompts[j].tolist()),continuation=decode(ids),reference_continuation=reference[j],generated_tokens=len(ids),eos=ended[j],repeated_4gram_fraction=rep,generated_ids=ids))
            result=dict(arm=i['config']['arm'],seed=i['seed'],validation_tokens=a.batches*2048,validation_nll=nll,validation_ppl=math.exp(nll),validation_top1=top1/(a.batches*2048),validation_top5=top5/(a.batches*2048),context_full_nll=losses[0],context_short_nll=losses[1],context_doc_offsets=[s for s,e in panel],samples=samples,wall_seconds=time.monotonic()-tick)
        with out.open('a') as f:f.write(json.dumps(result)+'\n')
        print(d.name,nll,top1/(a.batches*2048),'context_delta',np.mean(losses[1])-np.mean(losses[0]),'seconds',result['wall_seconds'],flush=True)
if __name__=='__main__':main()
