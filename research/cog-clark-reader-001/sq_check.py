"""Diagnostic: span exact match for the frozen heads on SQuAD validation positives."""
import argparse,json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from run import sq,read,norm,Head,Model,Config
from intake import sha
p=argparse.ArgumentParser();p.add_argument('artifacts',type=Path);p.add_argument('squad',type=Path);p.add_argument('--evidence',type=Path,default=Path('evidence'));a=p.parse_args()
torch.set_num_threads(2)
tp=a.artifacts/'nano-shared-corpus/tokenizer.json'
_,v=sq(Tokenizer.from_file(str(tp)),a.squad)
answers=[]
for row,(s,e) in v:
    k=row[1];of=row[2]
    answers.append(norm(row[3][of[s-k][0]:of[e-k][1]]) if s else None)
res={}
for arm in ('liquid','gru'):
    for seed in (17,29,43):
        cp=a.artifacts/f'nano-{arm}-{seed}'
        r=json.loads((cp/'receipt.json').read_text());f=cp/'checkpoint.pt';assert sha(f)==r['checkpoint_sha256']
        hfile=a.evidence/f'head-{arm}-{seed}.pt'
        if not hfile.exists():continue
        m=Model(Config(**r['identity']['config']));m.load_state_dict(torch.load(f,weights_only=True,map_location='cpu')['model']);m.eval()
        h=Head();h.load_state_dict(torch.load(hfile,weights_only=True,map_location='cpu'));h.eval()
        out=read(m,h,[row for row,_ in v])
        res[f'{arm}-{seed}']=dict(n=sum(x is not None for x in answers),em=sum(t==y for t,(y,s) in zip(answers,out) if t is not None))
print(json.dumps(res,indent=2))
