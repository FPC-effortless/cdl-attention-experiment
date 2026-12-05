"""Test training-only relation distillation, with an unchanged COG inference path."""
import argparse,collections,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent.parent
P=ROOT/'cog-dwie-pretrained'
sys.path.insert(0,str(P))
from pretrained import Encoder,Heads,base
SRC=ROOT/'cog-real-relations-002/dwie-benchmark/cog-real-relations-002'
sys.path.insert(0,str(SRC))
from evidence import Readout,decode,logits,eval_rows,compact,make_features
SEEDS=(107,113,127)
ARMS=('gold','distill','shuffled')
T=2.0
W=.5

@torch.no_grad()
def teacher_train(raw):
    assert len(raw)==614
    enc=Encoder()
    Z=[]
    for i,r in enumerate(raw,1):
        words=[w for s in r['sents'] for w in s]
        f,miss=enc(words);assert miss==0
        Z.append(f.half())
        if i%100==0:print('TRAIN features',i,'/614',flush=True)
    return Z

@torch.no_grad()
def teacher_features(raw,features,frozen,teacher,rel):
    # Use COG-proposed spans for both models, not teacher NER outputs.
    out=[]
    for st in range(0,len(raw),12):
        rs=raw[st:st+12]
        docs=[base.doc(r,rel) for r in rs]
        x,_=base.encode(docs);_,tags=frozen(x)
        for j,d in enumerate(docs):
            words=d['toks']
            gs=base.groups(base.predicted(tags[j].argmax(-1).numpy(),len(words)),words)
            v,_=teacher(features[st+j].float()[None])
            h,*_=make_features(teacher,v[0],gs,[len(words)],plan=False)
            out.append(h)
    return out

def fit(frozen,head,features,tp,opt,arm,seed,nrel):
    rng=random.Random(seed);ids=list(range(len(features)));rng.shuffle(ids)
    head.train()
    for st in range(0,len(ids),12):
        P=[];Y=[];Q=[]
        for i in ids[st:st+12]:
            row=features[i];n=len(row[5]);pos=row[6]
            if n<2:continue
            rest=[(a,b) for a in range(n) for b in range(n) if a!=b and (a,b) not in pos]
            pairs=list(sorted(pos))+rng.sample(rest,min(256,len(rest)))
            if not pairs:continue
            ix=torch.tensor(pairs)
            score=logits(frozen,head,row,ix,'endpoints')
            y=torch.zeros_like(score)
            yy=[(i,r) for i,ab in enumerate(pairs) for r in pos.get(ab,())]
            if yy:
                aa,bb=zip(*yy);y[aa,bb]=1
            P.append(score);Y.append(y)
            if arm!='gold':
                th,teacher=tp
                a,b=ix.unbind(-1);ha,hb=th[i][a],th[i][b]
                with torch.no_grad():
                    l=teacher.left(ha);r=teacher.right(hb)
                    q=teacher.out(l*r)+teacher.h(ha)+teacher.t(hb)
                Q.append((q/T).sigmoid())
        if not P:continue
        v=torch.cat(P);y=torch.cat(Y)
        loss=F.binary_cross_entropy_with_logits(v,y,pos_weight=torch.tensor(12.))
        if arm!='gold':
            q=torch.cat(Q)
            if arm=='shuffled':q=q.roll(1,0)
            loss=loss+W*T*T*F.binary_cross_entropy_with_logits(v/T,q)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()

def main():
    arg=argparse.ArgumentParser();arg.add_argument('--threads',default=3,type=int);x=arg.parse_args()
    torch.set_num_threads(x.threads)
    ds,olen=base.read()
    assert olen==[614,88,100] and list(map(len,ds))==olen
    m=json.loads((P/'RESULTS.json').read_text());codes=m['relation_codes'];rel={c:i for i,c in enumerate(codes+m['unseen'])}
    assert len(codes)==64
    teacher=Heads(len(codes),384,107).eval()
    teacher.load_state_dict(torch.load(P/'head-107.pt',weights_only=True,map_location='cpu'));teacher.requires_grad_(False)
    encoded=teacher_train(ds[0])
    allfit={}
    for seed in SEEDS:
        torch.manual_seed(seed)
        frozen=base.Model('local',len(codes)).eval()
        frozen.load_state_dict(torch.load(SRC.parent/'cog-real-relations'/f'local-{seed}.pt',weights_only=True,map_location='cpu'));frozen.requires_grad_(False)
        tr,dv,te=[decode(frozen,part,rel) for part in ds]
        h=teacher_features(ds[0],encoded,frozen,teacher,rel)
        assert all(len(c[5])==len(hh) for c,hh in zip(tr,h))
        init=Readout(len(codes)).state_dict();saved={}
        for arm in ARMS:
            model=Readout(len(codes));model.load_state_dict(init);opt=torch.optim.AdamW(model.parameters(),lr=.0015)
            hist=[];best=-1
            for i in range(4):
                fit(frozen,model,tr,(h,teacher),opt,arm,seed+i,len(codes))
                rows=eval_rows(frozen,model,dv,'endpoints')
                m=max((base.metrics(rows,c) for c in sorted(set(base.CUTS+(.05,.075,.975)))),key=lambda m:m['F1'])
                hist.append(m)
                if m['F1']>best:
                    best=m['F1'];ep=i+1;cut=m['threshold'];state={k:v.detach().clone() for k,v in model.state_dict().items()}
            model.load_state_dict(state)
            torch.save(state,f'{arm}-{seed}.pt')
            rows=eval_rows(frozen,model,te,'endpoints',cut=cut);score=base.metrics(rows,cut)
            out=compact(rows)
            Path(f'{arm}-{seed}.predictions.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
            saved[arm]=dict(epoch=ep,dev=hist,test=score,trainable=sum(p.numel() for p in model.parameters()))
            print(seed,arm,score,flush=True)
        allfit[seed]=saved
    Path('FITS.json').write_text(json.dumps({'seed_fits':allfit,'temperature':T,'teacher_weight':W,'teacher_readout_seed':107,'training_docs':614,'dev_docs':88,'benchmark_docs':100,'teacher_contextualized_docs':614},indent=2)+'\n')

if __name__=='__main__':main()
