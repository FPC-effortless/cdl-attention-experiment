"""Mechanism checks for the development-selected finalist and its parent."""
from learn025 import *
import ast,hashlib,sysconfig,time,math

def final_choice():
    winner=selection()
    arms=list(dict.fromkeys([winner,(0,0,0)]))
    scored={}
    for arm,mode in itertools.product(arms,('fresh','replay')):
        paths=[ROOT/f'long-{seed}-{name(arm)}-{mode}-640.json' for seed in SEEDS]
        if not all(p.exists() for p in paths):return None
        flags=[np.array(json.loads(p.read_text())[k],bool) for p in paths for k in ('near_novel','far_novel')]
        scored[(arm,mode)]=[int(sum(a.all((1,2,3)).sum() for a in flags)),int(sum(a[:,:,:,0].all((1,2)).sum() for a in flags)),int(sum(a[:,:,:,0].all(2).sum() for a in flags))]
    best=max(scored,key=scored.get)
    (ROOT/'final-selection.json').write_text(json.dumps({name(a)+'-'+m:scores for (a,m),scores in scored.items()}))
    return best

def prose():
    root=Path(sysconfig.get_path('stdlib'));blocks=[];details={}
    for filename in ('pathlib.py','argparse.py','textwrap.py','functools.py','inspect.py','statistics.py','dataclasses.py','enum.py'):
        path=root/filename
        if not path.is_file():path=root/filename[:-3]/'__init__.py'
        docs=[ast.get_docstring(n) for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,(ast.FunctionDef,ast.ClassDef,ast.Module))]
        raw='\n\n'.join(d for d in docs if d and len(d)>80).encode()
        sections=[raw[j:j+129] for j in range(0,len(raw)-128,129)]
        chosen=[sections[i] for i in np.linspace(0,len(sections)-1,min(24,len(sections)),dtype=int)] if sections else []
        details[filename]=[len(chosen),hashlib.sha256(b''.join(chosen)).hexdigest()]
        blocks.extend(chosen)
    return torch.tensor([list(b) for b in blocks]),details

@torch.inference_mode()
def check(job):
    seed,arm,mode=job
    m=build(seed,arm[2])
    if mode!='parent':m.load_state_dict(torch.load(ROOT/f'long-{seed}-{name(arm)}-{mode}-640.pt',weights_only=True))
    m.eval();records=panels()[1];out={}
    # Same held worlds and names, now with equal-length minimally different source labels.
    for label,pairs in [('first',(('Marp','Tarp'),)),('last',(('Marp','Marb'),)),('middle',(('Marp','Merp'),))]:
        assert not any(set(pairs[0])&set(row[2]) for ss in SEEDS for row in training(ss))
        out[label]=evaluate(m,'match','near',records,pairs,True)
    for pos in ('near','far'):
        for load in ('facts','spaces','none'):
            flags=[]
            for i in range(0,len(records),12):
                rows=[]
                for j,(w,ns) in enumerate(records[i:i+12],i):
                    pair=TEST[j%len(TEST)]
                    for src in (0,1):
                        full=make_rows(w,ns,pair,src,'match',pos)
                        for q in (0,4):
                            text,y=full[q]
                            start=text.index('Log: ',text.index(pair[src]+':'))
                            end=text.index('What code')
                            if load!='facts':text=text[:start]+(' '*(end-start) if load=='spaces' else '')+text[end:]
                            rows.append((text,y))
                z,y=s.old.forward(m,rows);flags.extend((z.argmax(1)==y).reshape(-1,2,2).int().tolist())
            out[pos+'_'+load]=flags
    blocks,details=prose();losses=[]
    for b in blocks.split(8):
        logits=m(b[:,:-1]);labels=b[:,1:]
        losses.extend((F.cross_entropy(logits.transpose(1,2),labels,reduction='none').mean(1)/math.log(2)).tolist())
    out['technical_prose']={'bpb':losses,'sources':details,'python':sys.version}
    (ROOT/f'checks-{seed}-{name(arm)}-{mode}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(check,[(seed,(0,0,0),'parent') for seed in SEEDS]))
        while not (ROOT/'selection.json').exists():time.sleep(2)
        best=final_choice()
        while best is None:
            time.sleep(4);best=final_choice()
        list(pool.map(check,[(seed,*best) for seed in SEEDS]))
