"""Matched historical native COG vs TRI attention, public real-text development."""
import argparse, hashlib, json, math, random, re, sys, tarfile, urllib.request
from pathlib import Path
import torch
from torch.nn import functional as F

def fit(root, old, train_path):
    import train as paired
    old = old.resolve()
    n = json.loads((old/'native/COMPLETE.json').read_text())
    assert n['steps']==1200 and n['seed']==9301 and n['nominal_targets']==4915200
    assert paired.digest(old/'native/weights.pt')==n['checkpoint_sha256']=='fe1b3995d2a064f3c4076bc989049ae05718abeaf80b515e7d6a0254bdc9e8b2'
    args=argparse.Namespace(train=old/'packed/train.jsonl',dev=old/'packed/dev.jsonl',
           manifest=train_path, out=root/'attention',arm='attention',seed=9301)
    if not (args.out/'COMPLETE.json').exists():
        paired.model_for=lambda seed,arm: paired.tri.build('17m','A'*12,seed)
        paired.main(args)
    a=json.loads((args.out/'COMPLETE.json').read_text())
    for k in ('seed','steps','nominal_targets','draw_sha256','train_sha256','dev_sha256','precision','torch','gpu'):
        assert a[k]==n[k],k
    assert abs(a['params']/n['params']-1)<.001
    assert paired.digest(args.out/'weights.pt')==a['checkpoint_sha256']
    return n,a

def panel(src,train_file,k=256):
    target=re.compile(r"(?<=\s)([A-Za-z]{2,24})[\s.!?,;:\"'”“’…]*\Z")
    term=re.compile(r'[a-z0-9]+')
    rows={}
    with src.open(encoding='utf8') as files:
      for ln in files:
        text=ln.strip()
        m=target.search(text)
        if not m: continue
        p=text[:m.start(1)].encode(); y=m.group(1).encode()
        if not 160<=len(p)<=512: continue
        exact=bool(re.search(rb'(?<![a-z])'+y.lower()+rb'(?![a-z])',p.lower()[:-96]))
        local=bool(re.search(rb'(?<![a-z])'+y.lower()+rb'(?![a-z])',p.lower()[-96:]))
        if local:continue
        h=hashlib.sha256(text.encode()).hexdigest()
        rows[h]=(h,p,y,exact)
    # Look up all evaluation 13-grams in the WikiText train corpus. First-word index
    # reduces tuple allocation; no whole-corpus n-gram table or model-dependent filter.
    starts={}
    for h,p,y,_ in rows.values():
        tok=term.findall((p+y).decode().lower())
        for j in range(len(tok)-12):
            g=' '.join(tok[j:j+13]); starts.setdefault(tok[j],{}).setdefault(g,set()).add(h)
    overlap=set()
    first=set(starts)
    with train_file.open() as file:
      for ln in file:
        tok=term.findall(json.loads(ln)['text'].lower())
        for j,u in enumerate(tok[:-12]):
          if u in first:
            ids=starts[u].get(' '.join(tok[j:j+13]))
            if ids:overlap.update(ids)
    chosen=sorted(v for h,v in rows.items() if h not in overlap)[:k]
    if len(chosen)!=k:raise ValueError(f'only {len(chosen)} eligible independent development passages')
    return chosen,dict(eligible=len(rows),shared_13gram=len(overlap),selected=len(chosen),
               indices_sha256=hashlib.sha256(''.join(v[0] for v in chosen).encode()).hexdigest())

def encode(bs,device): return torch.tensor([list(bs)],device=device)
@torch.inference_mode()
def score(model,p,y,device):
    cut=len(p)-96
    while p[cut]&0xc0==0x80:cut+=1
    short=p[cut:]
    w=encode(y,device)
    pre=encode(p[:cut],device); suf=encode(short+y[:-1],device)
    direct=model(encode(p+y[:-1],device))
    _,st=model(pre,carry=True)
    cached,_=model(suf,state=st,carry=True)
    reset=model(suf)
    def norm(z):
        return F.cross_entropy(z[0,-len(y):].float(),w[0],reduction='sum').item()
    return dict(full=norm(direct),carry=norm(cached),reset=norm(reset),
                cache_max_abs=(direct[:,-len(y):]-cached[:,-len(y):]).abs().max().item())

def fetch_dev(dest,expected):
    if dest.exists(): return
    url='https://zenodo.org/records/2630551/files/lambada-dataset.tar.gz?download=1'
    with urllib.request.urlopen(url,timeout=120) as resp, tarfile.open(fileobj=resp,mode='r|gz') as archive:
        for item in archive:
            if item.name=='lambada_development_plain_text.txt':
                if not item.isfile() or item.size>10_000_000: raise ValueError('Invalid dataset member')
                with archive.extractfile(item) as file: data=file.read()
                if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Wrong LAMBADA development bytes')
                dest.parent.mkdir(parents=True,exist_ok=True)
                tmp=dest.with_suffix('.tmp'); tmp.write_bytes(data); tmp.replace(dest)
                return
    raise FileNotFoundError('Official development member absent')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('old',type=Path);ap.add_argument('lambada_dev',type=Path)
    ap.add_argument('out',type=Path);ap.add_argument('shared_source',type=Path)
    ap.add_argument('dev_sha256')
    ap.add_argument('--audit-only',action='store_true')
    a=ap.parse_args()
    sys.path.insert(0,str(a.shared_source.resolve()))
    import train as paired
    import tri_parent as tri
    fetch_dev(a.lambada_dev,a.dev_sha256)
    assert paired.digest(a.lambada_dev)==a.dev_sha256
    orig=Path(tri.__file__).read_bytes()
    assert hashlib.sha1(f'blob {len(orig)}\0'.encode()+orig).hexdigest()=='5a0602df385663a169e853847c09a1fbe16cb914'
    assert paired.digest(Path(paired.__file__))=='cf50f7f03adc3b9392eb0b0f54128689601ef22a62fbd6049fc94fdde6748581'
    assert paired.digest(a.old/'packed/train.jsonl')=='3347bf23ce03e788044f237434fc41af369734532c64a8cc9186a2d62681c273'
    chosen,m=panel(a.lambada_dev,a.old/'packed/train.jsonl'); print('PREFIX_PANEL',json.dumps(m),flush=True)
    if a.audit_only:return
    assert torch.cuda.is_available()
    torch.set_float32_matmul_precision('high')
    a.out.mkdir(parents=True,exist_ok=True)
    n,b=fit(a.out,a.old,a.shared_source/'WIKITEXT_MANIFEST.json')
    rows={}
    for arm,r,source in [('native',n,a.old/'native'),('attention',b,a.out/'attention')]:
        cfg=('H' if arm=='native' else 'A')*12
        model=tri.build('17m',cfg,9301); ck=torch.load(source/'weights.pt',map_location='cpu',weights_only=True)
        assert ck['arm']==arm and ck['seed']==9301 and ck['steps']==1200
        model.load_state_dict(ck['model']);model=model.eval().cuda()
        rows[arm]=[dict(id=h,target_bytes=len(y),prompt_bytes=len(p),distant_repeat=f,**score(model,p,y,'cuda')) for h,p,y,f in chosen]
        assert all(math.isfinite(x['full']) and math.isfinite(x['carry']) and math.isfinite(x['reset']) for x in rows[arm])
        del model,ck
    def summary(xs):
        out={'n':len(xs)}
        for k in ('full','carry','reset'):
            out[k+'_bpb']=sum(x[k] for x in xs)/sum(x['target_bytes'] for x in xs)/math.log(2)
        out['max_cache_discrepancy']=max(x['cache_max_abs'] for x in xs)
        return out
    stats={k:{'all':summary(v), **({'distant_repeat':summary([x for x in v if x['distant_repeat']])} if any(x['distant_repeat'] for x in v) else {})} for k,v in rows.items()}
    nrows,arows=rows['native'],rows['attention']
    assert [x['id'] for x in nrows]==[x['id'] for x in arows]
    rng=random.Random(9301)
    draws=[rng.choices(range(len(nrows)),k=len(nrows)) for _ in range(10000)]
    def paired_interval(d):
        weights=[x['target_bytes'] for x in nrows]
        def ratio(js):return sum(d[i] for i in js)/sum(weights[i] for i in js)/math.log(2)
        s=sorted(ratio(j) for j in draws)
        return [ratio(range(len(d))),s[249],s[9749]]
    stats['paired_interval_bpb']={arm+'_reset_minus_carry':paired_interval([x['reset']-x['carry'] for x in r]) for arm,r in rows.items()}
    stats['paired_interval_bpb']['native_minus_attention_full']=paired_interval([n['full']-a['full'] for n,a in zip(nrows,arows)])
    paired.dump(a.out/'RESULTS.json',dict(panel=m,rows=rows,summary=stats,native_checkpoint=n['checkpoint_sha256'],attention_checkpoint=b['checkpoint_sha256']))
    print('PREFIX_PAIRED_COMPLETE',json.dumps(stats),flush=True)

if __name__=='__main__':main()
