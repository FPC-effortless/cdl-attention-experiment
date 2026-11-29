"""Matched fact adaptation with auxiliary next-byte training on separate technical documents."""
from final025 import *
import inspect,platform

@lru_cache(None)
def technical_training():
    files=('calendar.py','difflib.py','contextlib.py','fractions.py','heapq.py','random.py','shutil.py','tarfile.py','tempfile.py','weakref.py','pprint.py','zipfile/__init__.py','csv.py','numbers.py','traceback.py','decimal.py')
    held,_=prose()
    blocked={bytes(r.tolist()) for r in held}
    root=Path(sysconfig.get_path('stdlib'));rows=[];sources={}
    for filename in files:
        path=root/filename
        if not path.exists():continue
        docs=[ast.get_docstring(n) for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,(ast.FunctionDef,ast.ClassDef,ast.Module))]
        blob='\n\n'.join(d for d in docs if d and len(d)>80).encode()
        blocks=[blob[j:j+129] for j in range(0,len(blob)-128,129)]
        rows.extend(b for b in blocks if b not in blocked);sources[filename]=hashlib.sha256(blob).hexdigest()
    return torch.tensor([list(b) for b in rows]),sources

def adapt(job):
    seed,arm,mode,weight=job;m=build(seed,arm[2])
    m.load_state_dict(torch.load(ROOT/f'long-{seed}-{name(arm)}-{mode}-640.pt',weights_only=True))
    opt=optimizer(m);bank,sources=technical_training()
    rng=np.random.default_rng(seed+25651)
    for w,ns,p,lexdraw,posdraw,q in training(seed+901)[:160]:
        pair=p if arm[1] and lexdraw<.75 else BASE
        pos='far' if arm[0] and posdraw<.5 else 'near'
        rows=[g[j] for src in (0,1) for g in [make_rows(w,ns,pair,src,'match',pos)] for j in (0,q,4,4+q)]
        m.train();z,y=s.old.forward(m,rows);gap=(z[:,y[0]]-z[:,y[2]]).reshape(2,4)
        loss=F.cross_entropy(z,y)+.25*F.softplus(2.-(gap[:,0]-gap[:,2])).mean()
        b=bank[rng.integers(len(bank),size=4)]
        if weight:
            logits=m(b[:,:-1]);loss=loss+weight*F.cross_entropy(logits.transpose(1,2),b[:,1:])
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    tag=f'adapt-{seed}-{weight}';torch.save(m.state_dict(),ROOT/(tag+'.pt'))
    d=measure(m,panels()[1],TEST);valid,details=prose();bits=[]
    with torch.inference_mode():
        m.eval()
        for b in valid.split(8):
            bits.extend((F.cross_entropy(m(b[:,:-1]).transpose(1,2),b[:,1:],reduction='none').mean(1)/math.log(2)).tolist())
    d.update(bpb=bits,training_sources=sources,training_windows=len(bank))
    (ROOT/(tag+'.json')).write_text(json.dumps(d,separators=(',',':')))

if __name__=='__main__':
    torch.set_num_threads(1)
    best=choose()
    while best is None:time.sleep(4);best=choose()
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(adapt,[(s,*best,w) for w in (0,.05,.25) for s in SEEDS]))
