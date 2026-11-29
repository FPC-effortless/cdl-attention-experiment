"""Zero-shot unrestricted generation and paired teacher-forced evidence use on SQuAD v1.1."""
from pathlib import Path
import sys,json,re,string,collections,math
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'cog-directive-scope-035'))
from scope035 import torch,base,SEEDS
from checkpoint035 import rebuild
def norm(s):
    s=s.lower().translate(str.maketrans('','',string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())
def score(a,b):
    x,y=norm(a).split(),norm(b).split();hit=sum((collections.Counter(x)&collections.Counter(y)).values())
    return int(x==y),2*hit/(len(x)+len(y)) if hit else 0.
def ids(s):return torch.tensor([list(s.encode())])
@torch.inference_mode()
def worker(seed):
    torch.set_num_threads(1);dataset=json.loads((P/'devpanel.json').read_text());out={}
    for arch in ('033','035'):
        model=base(seed) if arch=='033' else rebuild(P.parent/'cog-directive-scope-035'/f'COG035-{seed}.pt','selective')
        for case in ('evidence','swapped'):
            rows=[]
            for i,r in enumerate(dataset):
                donor=r if case=='evidence' else dataset[(i+2)%len(dataset)]
                assert case=='evidence' or r['title']!=donor['title']
                prompt=donor['context']+'\nQuestion: '+r['question']+'\nAnswer: '
                state=None
                for x in ids(prompt).split(192,dim=1):z,state=model(x,state=state,carry=True)
                gold=ids(r['answers'][0]);nextlog=z[:,-1]
                rest=model(gold,state=state);preds=torch.cat((nextlog[:,None],rest[:,:-1]),1)
                nll=-preds.log_softmax(-1).gather(-1,gold[...,None]).sum().item()
                ans=[]
                for j in range(32):
                    tok=int(nextlog.argmax(1)); 
                    if tok in (0,10,13):break
                    ans.append(tok);z,state=model(torch.tensor([[tok]]),state=state,carry=True);nextlog=z[:,-1]
                raw=bytes(ans).decode(errors='replace');v=[score(raw,y) for y in r['answers']]
                rows.append(dict(id=r['id'],prediction=raw,em=max(a for a,b in v),f1=max(b for a,b in v),nll=nll,bytes=gold.numel()))
            out[arch+'-'+case]=rows;(P/f'qa-{seed}.json').write_text(json.dumps(out))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(worker,SEEDS))
