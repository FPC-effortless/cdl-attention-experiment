"""Post-training diagnostics; no training or promotion. Exact checkpoint receipts required."""
import argparse, contextlib, hashlib, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import build, count, Native, MHA

LENGTHS=(256,768,2048,8192)
N_WORLDS=64
N_DOCS=32
SEED=832615

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ids(b):return torch.tensor(list(b),dtype=torch.long)[None]
def check_load(path):
    path=Path(path); r=json.loads((path.parent/'result.json').read_text()); c=torch.load(path,map_location='cpu',weights_only=True)
    l=r['lock']; assert r['checkpoint_sha256']==sha(path) and r['stage_complete'] and r['reload_verified']
    assert c['lock']==l and c['step']==r['step']==1024*r['stage'] and r['targets']==r['step']*16*768
    assert sha(Path(__file__).with_name('model.py'))==l['sources']['model.py']
    m=build('1.7m',l['arm'],l['seed']);assert vars(m.cfg)==l['config'] and count(m)==l['parameters']
    m.load_state_dict(c['weights'],strict=True);return m.eval(),r

@torch.inference_mode()
def prefill(m,prompt,chunk=256):
    assert prompt; state=None
    for x in ids(prompt).split(chunk,dim=1):z,state=m(x,state,carry=True)
    return z[:,-1],state

@torch.inference_mode()
def suffix_logp(m,prompt,options,chunk=256):
    last,state=prefill(m,prompt,chunk); results=[]
    # Immutable returned states; never replace the prefix state for the next option.
    for opt in options:
        x=ids(opt); z=last[:,None]
        if x.shape[1]>1:
            more,_=m(x[:,:-1],state,carry=True);z=torch.cat((z,more),1)
        lp=z.log_softmax(-1).gather(-1,x[...,None]).sum().item();results.append(lp)
    return results

@torch.inference_mode()
def greedy(m,prompt,n=4):
    last,state=prefill(m,prompt);out=bytearray()
    for i in range(n):
        token=last.argmax(-1);out.append(int(token.item()));z,state=m(token[:,None],state,carry=True);last=z[:,-1]
    return bytes(out)

FILL=(b'The archive is open on weekdays. Its staff keep the shelves in order. '
      b'An old clock hangs beside the door. The hallway has several windows. ')
def world(i,length,mode):
    # Same paired prompt and candidates except for swapping the two owner's assignments.
    # IDs are raw ASCII bytes, never given as oracle addresses or constraints at inference.
    rng=random.Random(SEED+i); a,b=rng.sample(range(1000,10000),2);a,b=str(a).encode(),str(b).encode()
    old=str(rng.choice([x for x in range(1000,10000) if str(x).encode() not in (a,b)])).encode()
    who=rng.choice((b'Mira',b'Tari'));other=b'Tari' if who==b'Mira' else b'Mira'
    def prompt(v,w):
        first=who+b"'s locker code is "+v+b'. '+other+b"'s locker code is "+w+b'. '
        if mode=='revision': first=who+b"'s original locker code was "+old+b'. '+first
        tail=b'Question: What is '+who+b"'s current locker code?\nAnswer: "
        n=length-len(first)-len(tail);assert n>=0
        # Space-delimited distractor filler, identical in the paired prompts.
        fill=(FILL*(n//len(FILL)+1))[:n];return first+fill+tail
    return (prompt(a,b),prompt(b,a)),(a,b),(old if mode=='revision' else None)

@contextlib.contextmanager
def suppress(m,kind):
    handles=[]
    for b in m.blocks:
        target=b.direct if kind=='native_read' and isinstance(b,Native) else b.side.proj if kind=='unified_side' and isinstance(b,Native) and b.side is not None else b.out if kind=='attention_mix' and isinstance(b,MHA) else None
        if target is not None:handles.append(target.register_forward_hook(lambda mod,args,out:torch.zeros_like(out)))
    try:yield len(handles)
    finally:
        for h in handles:h.remove()

@torch.inference_mode()
def retrieval(m,length,n,mode,do_greedy=True):
    records=[]
    for i in range(n):
        prompts,opts,old=world(i,length,mode);p1,p2=prompts;a,b=opts
        options=[a,b]+([old] if old is not None else [])
        l1,l2=suffix_logp(m,p1,options),suffix_logp(m,p2,options)
        row={'world':i,'correct_pair':l1[0]>max(l1[1:]) and l2[1]>max(l2[:1]+l2[2:]),'margin_a':l1[0]-max(l1[1:]),'margin_b':l2[1]-max(l2[:1]+l2[2:]),'logp_a':l1,'logp_b':l2,'answer_a':a.decode(),'answer_b':b.decode()}
        if do_greedy:
            g1,g2=greedy(m,p1),greedy(m,p2);row.update(greedy_pair=g1==a and g2==b,greedy_a_hex=g1.hex(),greedy_b_hex=g2.hex(),absent_count=int(g1 not in options)+int(g2 not in options))
        records.append(row)
    return {'length_bytes':length,'mode':mode,'worlds':n,'paired_likelihood_correct':sum(r['correct_pair'] for r in records),'mean_margin_nats':sum(r['margin_a']+r['margin_b'] for r in records)/(2*n),'paired_greedy_correct':sum(r['greedy_pair'] for r in records) if do_greedy else None,'absent_greedy_outputs':sum(r['absent_count'] for r in records) if do_greedy else None,'records':records}

@torch.inference_mode()
def natural_context(m,root,length,n=N_DOCS):
    data=np.memmap(root/'dev.bin',dtype=np.uint8,mode='r');off=np.load(root/'dev_offsets.npy',allow_pickle=False)
    assert len(data)==5029466 and len(off)==283
    manifest=json.loads((root/'manifest.json').read_text());assert sha(root/'manifest.json')=='2955e5b6e772cf4539615b0585c1b522f7cf168c3c8e47c95b29dc97dda40c35'
    for name in ('dev.bin','dev_offsets.npy'):assert sha(root/name)==manifest['files'][name]
    suffix=128;eligible=[i for i,(a,b) in enumerate(zip(off[:-1],off[1:])) if b-a>=length+suffix]
    rng=random.Random(SEED+length);rng.shuffle(eligible);assert len(eligible)>=n,(length,len(eligible))
    chosen=eligible[:n];records=[]
    for i,doc in enumerate(chosen):
        start=int(off[doc]);other=chosen[(i+1)%n];alt=int(off[other]);raw=bytes(data[start:start+length+suffix]);altbytes=bytes(data[alt:alt+length-128]);prefix=raw[:length];target=raw[length:];changed=altbytes+prefix[-128:]
        p=suffix_logp(m,prefix,[target])[0];q=suffix_logp(m,changed,[target])[0]
        records.append({'doc_index':doc,'replacement_doc_index':other,'original_nll':-p,'swapped_nll':-q,'target_bytes':suffix})
    den=n*suffix*math.log(2);return {'length_bytes':length,'documents':n,'suffix_targets':n*suffix,'original_bpb':sum(r['original_nll'] for r in records)/den,'swapped_bpb':sum(r['swapped_nll'] for r in records)/den,'delta_bpb':sum(r['swapped_nll']-r['original_nll'] for r in records)/den,'records':records}

def state_bytes(s):
    if torch.is_tensor(s):return s.numel()*s.element_size()
    if isinstance(s,(tuple,list)):return sum(state_bytes(v) for v in s)
    return 0

@torch.inference_mode()
def resource(m,length):
    prompt=(FILL*(length//len(FILL)+1))[:length];times=[];decode=[];sizes=[]
    for _ in range(3):
        t=time.perf_counter();z,s=prefill(m,prompt);times.append(time.perf_counter()-t);sizes.append(state_bytes(s));t=time.perf_counter()
        for j in range(16):zz,s=m(z.argmax(-1)[:,None],s,carry=True);z=zz[:,-1]
        decode.append((time.perf_counter()-t)/16)
    return {'length_bytes':length,'prefill_seconds_median':float(np.median(times)),'decode_seconds_per_byte_median':float(np.median(decode)),'state_payload_bytes':sizes[0],'repeats':3}

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);m,r=check_load(a.checkpoint)
    result={'receipt':r,'evaluation_source_sha256':sha(__file__),'threads':a.threads,'scientific_status':'exploratory_dev_diagnostics_not_final_qualification','retrieval':[],'natural_context':[],'resources':[],'ablation':{}}
    a.out.mkdir(parents=True,exist_ok=False)
    def save():
        tmp=a.out/'results.tmp';tmp.write_text(json.dumps(result,indent=2));tmp.replace(a.out/'results.json')
    for length in LENGTHS:
        for mode in ('binding','revision'):
            result['retrieval'].append(retrieval(m,length,N_WORLDS,mode));save()
        result['natural_context'].append(natural_context(m,a.data,length));save()
        result['resources'].append(resource(m,length));save()
    # Matched inference interventions, same 64 paired worlds, no retraining.
    for kind in ('native_read','unified_side','attention_mix'):
        with suppress(m,kind) as n:
            if n:result['ablation'][kind]={'modules_suppressed':n,'retrieval':retrieval(m,768,N_WORLDS,'revision',False),'natural_context':natural_context(m,a.data,768)};save()
    result['complete']=True;save()
if __name__=='__main__':main()
