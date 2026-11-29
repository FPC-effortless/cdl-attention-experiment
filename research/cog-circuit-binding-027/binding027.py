"""Boundary-oracle and autonomous register diagnostics on minimally different source labels."""
from study027 import *
from learn025 import make_rows,evaluate,names,key
from circuit import F,scan
from flow026 import s
import time
def held():
    rng=np.random.default_rng(27431)
    ban={n for seed in SEEDS for w,ns,*_ in training(seed+2700)[:128] for n in ns}
    used=set();records=[];pairs=[];similar=[]
    while len(records)<64:
        v=rng.integers(4,size=4);ids=rng.permutation(4)
        if v[0]==v[1] or len(set(v))==4:continue
        target=int(rng.integers(2));w=(ids,v,target,int(rng.choice([k for k in range(4) if k not in v[:2]])))
        if key(w) in used:continue
        used.add(key(w));ns=names(rng)
        while ban.intersection(ns):ns=names(rng)
        def word():return ''.join(rng.choice(list(chars)) for chars in ('BCDFGHJKLMNPRSTVWZ','aeiou','bcdfghjklmnprstvwz','bcdfghjklmnprstvwz'))
        a,b=word(),word()
        while a==b:b=word()
        c=a[:-1]+rng.choice(list('bcdfghjklmnprstvwz'.replace(a[-1],'')))
        records.append((w,ns));pairs.append((a,b));similar.append((a,c))
    return records,pairs,similar

@torch.inference_mode()
def internals(m,records,pairs,pos):
    layer=m.parent.core.blocks[0];out=[]
    for i in range(0,len(records),8):
        texts=[];ends=[];rule=[];digits=[]
        for j,(w,ns) in enumerate(records[i:i+8],i):
            pair=pairs[j]
            for src in (0,1):
                rows=make_rows(w,ns,pair,src,'match',pos)
                for q in (0,4):
                    t=rows[q][0];texts.append(t)
                    at=t.index(pair[src]+':')
                    rule.append(t.index('Rule: ')+9);ends.append(at+3);digits.append(t.index(':',at+5)+1)
        x=s.old.ids(texts);h,_,_=m.parent.local(x,m.parent.core.emb);u=layer.norm(h)
        z,g=layer.inp(u).chunk(2,-1);g=(.5+.49*g.sigmoid()).unflatten(-1,(D//2,2)).mean(-1,keepdim=True).expand(*g.shape[:-1],D//2,2).flatten(-2)
        r,_=scan(z.tanh(),g)
        enc=F.normalize(layer.encoder(u),dim=-1)
        gate=layer.load_key(u+r).sigmoid()
        if layer.hold:gate=(gate>.5).float()
        reg,_=scan(enc,(1-gate).expand_as(enc))
        before=torch.cat((torch.zeros_like(reg[:,:1]),reg[:,:-1]),1)
        score=(F.normalize(before,dim=-1)*enc).sum(-1,keepdim=True)
        raw=score if layer.compare else layer.linear_match(torch.cat((before,enc),-1)).tanh()
        match,_=scan(raw,1-layer.sample_match(u+r).sigmoid())
        ix=torch.arange(len(x))
        for arr in [torch.stack(((enc[ix,ends]*enc[ix,rule]).sum(-1),
                    (enc[ix,ends]*F.normalize(reg[ix,torch.tensor(ends)-4],dim=-1)).sum(-1),
                    score[ix,ends,0],layer.strength*match[ix,digits,0]),1)]:
            out.extend(arr.reshape(-1,2,4).tolist())
    return out

def run(job):
    seed,code=job;m=restore(seed,code);records,pairs,similar=held()
    d={};diag={}
    for typ,p in [('random',pairs),('one_letter',similar)]:
        for pos in ('near','far'):
            tag=typ+'_'+pos
            d[tag]=evaluate(m,'match',pos,records,p,True)
            if code!='native':diag[tag]=internals(m,records,p,pos)
    if code!='native':
        with torch.no_grad():m.parent.core.blocks[0].strength.zero_()
        d['ablate_random_far']=evaluate(m,'match','far',records,pairs,True)
    (ROOT/f'held-{seed}-{code}.json').write_text(json.dumps({'out':d,'diag':diag},separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    while not (ROOT/'selection.json').exists():time.sleep(2)
    best=json.loads((ROOT/'selection.json').read_text())['best']
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(run,[(seed,c) for c in sorted(set(('native','111',best,'001','000'))) for seed in SEEDS]))
