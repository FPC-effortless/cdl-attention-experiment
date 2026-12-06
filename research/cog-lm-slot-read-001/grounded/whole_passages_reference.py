"""Boundary-aligned replay: move one shared trailing ASCII space into the target."""
import argparse, gc, hashlib, json, random, statistics, re, sys
from collections import defaultdict
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
import transformers
from native_evidence import WORD
from whole_passages_data import h,jd
def load_panel(path):
    rows=json.loads(path.read_bytes())
    assert h(jd(rows))=='7f595cc3ca81b977adb9a7775aa2ba7ba3447ccabb98d9a4241a5a5c782fd2b8'
    return [(v['id'],v['id'],v['target'].encode(),{k:s.encode() for k,s in v['prompts'].items()}) for v in rows]

import grounded_train as g

PIN={
 'gpt2':('openai-community/gpt2','607a30d783dfa663caf39e06633721c8d4cfcd7e'),
 'qwen':('Qwen/Qwen2.5-0.5B','060db6499f32faf8b98477b0a26969ef7d8b9987')}
PANEL='4b5f068e47736af0028ffaabf3f5e970ce1e17243775e79756e1dbc5545377ab'
KEYS=('full','foil','local')

class Decided(StoppingCriteria):
    def __init__(self, tk, targets, start):self.tk,self.targets,self.start=tk,targets,start
    def __call__(self, input_ids, scores, **kwargs):
        texts=self.tk.batch_decode(input_ids[:,self.start:],clean_up_tokenization_spaces=False,skip_special_tokens=True)
        outs=[v.encode() for v in texts]
        return torch.tensor([len(o)>len(t) or not t.startswith(o) for o,t in zip(outs,self.targets)],device=input_ids.device,dtype=torch.bool)

def encode(tok, raw):
    try: s=raw.decode('utf-8')
    except UnicodeDecodeError: return None
    ids=tok.encode(s,add_special_tokens=False)
    if tok.decode(ids,clean_up_tokenization_spaces=False,skip_special_tokens=False).encode('utf-8')!=raw:return None
    if any(i in tok.all_special_ids for i in ids):return None
    return ids

def ci(rows, key):
    groups=defaultdict(list)
    for r in rows: groups[r['article']].append(int(r['scores']['full']['exact'])-int(r['scores'][key]['exact']))
    parts=list(groups.values()); s=random.Random(9833)
    vals=sorted(statistics.mean(x for group in s.choices(parts,k=len(parts)) for x in group) for _ in range(10000))
    return [vals[249], vals[9749]]

@torch.inference_mode()
def main(a):
    torch.set_num_threads(a.threads)
    official=load_panel(a.dev)
    assert len(official)==64
    # Compute one common subset before loading any model outputs.
    selected=list(a.models)
    tok={name:AutoTokenizer.from_pretrained(str(a.root/name),local_files_only=True,trust_remote_code=False,padding_side='left') for name in selected}
    cohort=[]
    shifted=0
    for cid,title,span,conditions in official:
        assert span.startswith(b' '); shifted+=1
        ids={name:{k:encode(tok[name],raw) for k,raw in conditions.items()} for name in selected}
        if any(v is None for m in ids.values() for v in m.values()):continue
        cohort.append((cid,g.digest(title.encode()),span,ids))
    assert len(cohort)==64, 'Do not silently alter the locked panel'
    print('PANEL',len(cohort),len({r[1] for r in cohort}),flush=True)
    a.out.mkdir(exist_ok=True,parents=True)
    for name in selected:
        tk=tok[name]
        tk.pad_token=tk.eos_token
        m=AutoModelForCausalLM.from_pretrained(str(a.root/name),local_files_only=True,use_safetensors=True,trust_remote_code=False,torch_dtype='float32').eval().to(a.device)
        rows=[dict(id=cid,article=art,scores={}) for cid,art,_,_ in cohort]
        cases=[(i,k,row[2],row[3][name][k]) for i,row in enumerate(cohort) for k in KEYS]
        # Similar prefix lengths within each batch; restore original ID ordering in receipts.
        cases.sort(key=lambda v:len(v[-1]))
        for start in range(0,len(cases),a.batch):
            batch=cases[start:start+a.batch]
            x=tk.pad({'input_ids':[u[-1] for u in batch]},return_attention_mask=True,return_tensors='pt').to(a.device)
            pred=m.generate(**x,max_new_tokens=26,stopping_criteria=StoppingCriteriaList([Decided(tk,[x[2] for x in batch],x.input_ids.size(1))]),do_sample=False,pad_token_id=tk.pad_token_id,eos_token_id=tk.eos_token_id,use_cache=True)
            outs=tk.batch_decode(pred[:,x.input_ids.size(1):],clean_up_tokenization_spaces=False,skip_special_tokens=True)
            for (i,k,span,ids),out in zip(batch,outs):
                decoded=out.encode('utf-8')
                got=decoded[:len(span)+1]
                exact=got.startswith(span) and not re.match(WORD,got[len(span):])
                rows[i]['scores'][k]=dict(exact=bool(exact),output_sha256=g.digest(got))
            if start//a.batch%10==0:print(name,start+len(batch),len(cases),flush=True)
        n=len(cohort)
        score={k:sum(r['scores'][k]['exact'] for r in rows) for k in KEYS}
        intervals={k:ci(rows,k) for k in ('foil','local')}
        paired={k:{'gain':sum(r['scores']['full']['exact'] and not r['scores'][k]['exact'] for r in rows),'loss':sum(r['scores'][k]['exact'] and not r['scores']['full']['exact'] for r in rows)} for k in ('foil','local')}
        passed=(score['full']>=8 and min(score['full']-score['foil'],score['full']-score['local'])>=6 and intervals['foil'][0]>0)
        files={p.name:g.sha(p) for p in sorted((a.root/name).iterdir()) if p.suffix in ('.json','.safetensors')}
        j=dict(prompt_mode='word_boundary_aligned',shifted=shifted,model=name,source=PIN[name],parameters=sum(p.numel() for p in m.parameters()),device=a.device,torch=str(torch.__version__),transformers=transformers.__version__,script=g.sha(Path(__file__)),files=files,n=n,panel_sha256=g.digest(''.join(r['id'] for r in rows).encode()),exact=score,paired=paired,cluster_95=intervals,positive_control=passed,rows=rows)
        g.put(a.out/f'{name}.json',j)
        print('RESULT',json.dumps({k:v for k,v in j.items() if k!='rows'}),flush=True)
        del m
        gc.collect()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('public-controls'))
    p.add_argument('--dev',type=Path,default=Path('dev-v1.1.json'))
    p.add_argument('--out',type=Path,default=Path('boundary-control'))
    p.add_argument('--models',choices=tuple(PIN),nargs='+',default=list(PIN))
    p.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--batch',type=int,default=16)
    main(p.parse_args())
