import hashlib,json
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from train import ROOT,data,stats
def features(x):
    w,i,_,_,lemma=x
    f={'bias','pred='+w[i],'lemma='+lemma}
    f.update('word='+s for s in w)
    f.update('bigram='+a+' '+b for a,b in zip(w,w[1:]))
    f.update('pos='+str(j-i)+':'+w[j] for j in range(max(0,i-5),min(len(w),i+6)))
    return sorted({int.from_bytes(hashlib.blake2b(s.encode(),digest_size=4).digest(),'little')%65536 for s in f})
def collate(rows):
    a,ys=zip(*rows);off=np.cumsum([0]+[len(x) for x in a[:-1]])
    return torch.tensor([v for x in a for v in x]),torch.from_numpy(off),torch.tensor(ys)
def main():
    raw,_,_,_=data()
    enc={k:[(features(x),x[2]) for x in v] for k,v in raw.items()}
    ev={s:DataLoader(enc[s],batch_size=256,collate_fn=collate) for s in ('dev','test')}
    torch.manual_seed(104);g=torch.Generator().manual_seed(104)
    tr=DataLoader(enc['train'],batch_size=128,collate_fn=collate,shuffle=True,generator=g)
    model=nn.EmbeddingBag(65536,1,mode='sum');nn.init.zeros_(model.weight)
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.05)
    def evpred(s):
        with torch.inference_mode():return [int(p) for t,o,_ in ev[s] for p in (model(t,o).squeeze(1)>=0)]
    best=(-1,0,None);history=[]
    for ep in range(1,7):
        for t,o,y in tr:
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(model(t,o).squeeze(1),y.float())
            loss.backward();opt.step()
        z=stats([x[2] for x in raw['dev']],evpred('dev'),raw['dev']);history.append(z)
        if z['balanced_accuracy']>best[0]:best=(z['balanced_accuracy'],ep,model.weight.detach().clone())
    with torch.no_grad():model.weight.copy_(best[2])
    p=evpred('test');o=dict(model='linear hashed word/target/bigram/log-position features',best_epoch=best[1],dev=history,test=stats([x[2] for x in raw['test']],p,raw['test']),predictions=p)
    (ROOT/'LEXICAL_RESULTS.json').write_text(json.dumps(o,separators=(',',':'))+'\n')
    print(json.dumps(o['test']))
if __name__=='__main__':main()
