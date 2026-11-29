"""Exact replay of the first-layer delta matrix partitioned by assertion headers, digits and other bytes."""
from prose import P,torch,base,SEEDS
from scope035 import np,re,s,change,make_rows,reg,read
from concurrent.futures import ProcessPoolExecutor
import json,itertools
def partition(t,marker):
    parts=[];pos=0
    for m in re.finditer(re.escape(marker)+r':|[0-3]',t):
        if pos<m.start():parts.append(('other',slice(pos,m.start())))
        parts.append(('digit' if m[0].isdigit() else 'header',slice(*m.span())));pos=m.end()
    if pos<len(t):parts.append(('other',slice(pos,len(t))))
    return parts
@torch.inference_mode()
def worker(seed):
    torch.set_num_threads(1);model=base(seed);native=reg.delta;ds=read(P.parent/'cog-directive-scope-035'/'confirm.json');res={}
    for mk in ('Daily memo','Desk','Local file'):
        data=[(t.split('What code for ')[0],'What code for '+t.split('What code for ')[1],y) for w,n,p in ds for src in (0,1) for t,y in make_rows(w,n,p,src,'match','far')]
        flags={};checks=[]
        for off in range(0,len(data),64):
            pre,ques,y=zip(*data[off:off+64]);bad=[change(t,mk) for t in pre];conds=[bad,pre];donors=[];part=[]
            for rows,label in zip(conds,(mk,'Log')):
                def capture(k,v,q,g,b):
                    msg,end=native(k,v,q,g,b);donors.append((k,v,q,g,b,end));return msg,end
                try:
                    reg.delta=capture;_,st=model(s.old.ids(rows),carry=True)
                    if label==mk:state=st
                finally:reg.delta=native
                cuts=partition(rows[0],label);assert all(partition(t,label)==cuts for t in rows);part.append(cuts)
            for mask in range(8):
                bank=donors[0][-2];classes=('header','digit','other')
                for j,(name,_) in enumerate(part[0]):
                    src=int(bool(mask&(1<<classes.index(name))));kind,sl=part[src][j];assert kind==name
                    k,v,q,g,_,_=donors[src];_,bank=native(k[:,sl],v[:,sl],q[:,sl],g[:,sl],bank)
                if mask in (0,7):checks.append((bank-donors[int(mask==7)][-1]).abs().max().item())
                def inject(k,v,q,g,b):return native(k,v,q,g,bank)
                try:
                    reg.delta=inject;pred=model(s.old.ids(ques),state=state)[:,-1].argmax(1)
                finally:reg.delta=native
                flags.setdefault(mask,[]).extend((pred==torch.tensor(y)).tolist())
        assert max(checks)<.001,max(checks)
        res[mk]={str(mask):np.stack((a[...,0].all(2).sum(1),a.all((1,2,3))),1).tolist() for mask,row in flags.items() for a in [np.reshape(row,(-1,2,2,4))]}
        res[mk]['error']=max(checks);(P/f'segment-{seed}.json').write_text(json.dumps(res))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(worker,SEEDS))
