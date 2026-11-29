"""Matched source-rule reversals, direct-action controls, and cue relocation in native COG."""
import sys, itertools, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cog-source-binding-023'))
from study023 import restore, names, worlds, render, s, np, torch, F, SEEDS
from disjoint import key

PAIRS=(('File','Tale'),('Fact','Myth'),('Note','Saga'))
HELD=(('Jova','Meku'),('Piru','Zalo'))
ARMS=list(itertools.product(('match','action'),('far','near'),('single','multi')))

def make_rows(world,roster,pair,source,kind,position,mask=False):
    rows=[]
    for accept in (True,False):
        label=pair[source if accept else 1-source] if kind=='match' else ('Take' if accept else 'Skip')
        instruction='Rule: '+label+'. '
        if mask:instruction=' '*len(instruction)
        role='File' if accept else 'Tale'
        for text,y in render(world,roster,'facts',role):
            start=text.index(role+':')
            a,b=text[:start],text[start:].replace(role+':',pair[source]+':',1)
            rows.append(((instruction+a+b if position=='far' else a+instruction+b),y))
    return rows

def stream(seed):
    rng=np.random.default_rng(seed+24103)
    for _ in range(256):
        w=worlds(1,rng)[0]
        ns=names(rng)
        roster=ns if rng.random()<.6 else s.NAMES
        yield w,roster,int(rng.integers(len(PAIRS))),int(rng.integers(2))

def panel(n,randseed):
    used=set()
    spellings=set()
    for seed in SEEDS:
        for w,ns,_,_ in stream(seed):
            used.add(key(w));spellings.update(ns)
    rng=np.random.default_rng(randseed)
    records=[]
    while len(records)<n:
        w=worlds(1,rng)[0]
        if key(w) in used:continue
        used.add(key(w))
        ns=names(rng)
        while set(ns)&spellings:ns=names(rng)
        records.append((w,ns))
    return records

@torch.inference_mode()
def evaluate(m,kind,pos,records,pairset,fresh,mask=False):
    m.eval()
    flags=[]
    for i in range(0,len(records),8):
        rows=[]
        for j,(w,ns) in enumerate(records[i:i+8],i):
            for src in range(2):
                rows.extend(make_rows(w,ns if fresh else s.NAMES,pairset[j%len(pairset)],src,kind,pos,mask))
        z,y=s.old.forward(m,rows)
        flags.extend((z.argmax(1)==y).reshape(-1,2,2,4).int().tolist())
    return flags

def fit(job):
    seed,kind,pos,lex=job
    m=restore(seed,'owner','ctx-{}-owner-2')
    opt=torch.optim.AdamW(m.parameters(),lr=.00035,betas=(.9,.95))
    for w,ns,idx,src in itertools.islice(stream(seed),128):
        rows=make_rows(w,ns,PAIRS[idx if lex=='multi' else 0],src,kind,pos)
        m.train()
        z,y=s.old.forward(m,rows)
        loss=F.cross_entropy(z,y)
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    tag='-'.join(map(str,job))
    torch.save(m.state_dict(),ROOT/(tag+'.pt'))
    data=panel(32,24901)
    out={k:evaluate(m,kind,pos,data,pairs,fresh) for k,pairs,fresh in
         [('familiar',PAIRS[:1],False),('names',PAIRS[:1],True),('joint',HELD[:1],True)]}
    (ROOT/(tag+'.json')).write_text(json.dumps(out,separators=(',',':')))

def seal_panel():
    dev=panel(32,24901)
    exclude={key(w) for w,_ in dev}
    return [(w,n) for w,n in panel(112,24922) if key(w) not in exclude][:80]

def audit(job):
    seed,kind,pos,lex,trained=job
    m=restore(seed,'owner','ctx-{}-owner-2')
    tag='-'.join(map(str,job[:4]))
    if trained:m.load_state_dict(torch.load(ROOT/(tag+'.pt'),weights_only=True))
    else:tag+='-parent'
    data=seal_panel()
    conditions=[('familiar',PAIRS[:1],False,pos,False),('names',PAIRS[:1],True,pos,False),
                ('joint',HELD[1:],True,pos,False),('relocated',PAIRS[:1],True,'near' if pos=='far' else 'far',False),
                ('masked',PAIRS[:1],True,pos,True)]
    out={k:evaluate(m,kind,at,data,pairs,fresh,mask) for k,pairs,fresh,at,mask in conditions}
    assert not np.asarray(out['masked']).all(2)[:,:,0].any()
    (ROOT/('audit-'+tag+'.json')).write_text(json.dumps(out,separators=(',',':')))

def winners():
    chosen={}
    for kind in ('match','action'):
        def score(arm):
            strict=target=0
            for seed in SEEDS:
                d=json.loads((ROOT/('-'.join(map(str,(seed,*arm)))+'.json')).read_text())
                for k in ('names','joint'):
                    a=np.array(d[k])
                    strict+=a.all((1,2,3)).sum()
                    target+=a[:,:,:,0].all((1,2)).sum()
            return int(strict),int(target)
        scores={a:score(a) for a in ARMS if a[0]==kind}
        chosen[kind]=max(scores,key=scores.get)
        (ROOT/(kind+'-scores.json')).write_text(json.dumps({'-'.join(k):v for k,v in scores.items()}))
    return chosen

if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(6) as ex:
        list(ex.map(fit,[(seed,*arm) for arm in ARMS for seed in SEEDS]))
        choices=winners()
        jobs={(seed,*arm,t) for arm in choices.values() for seed in SEEDS for t in (0,1)}
        # Compare mechanisms with identical placement and lexical training.
        for arm in choices.values():
            jobs.update((seed,kind,*arm[1:],1) for kind in ('match','action') for seed in SEEDS)
        list(ex.map(audit,sorted(jobs)))
