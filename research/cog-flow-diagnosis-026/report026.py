"""Compute paired checkpoint-conditional summaries and verify the selected checkpoints."""
from independent026 import *
from collections import defaultdict
import hashlib,zipfile,io
def read(f):return json.loads(f.read_text())
def metric(a):
    x=np.array(a,bool)
    return [int(x[:,:,:,0].all(2).sum()),int(x.all((1,2,3)).sum())]
def main():
    best=read(ROOT/'selection.json')['best']
    result={'winner':best,'intervention':{},'attenuation':{},'repairs':{}}
    for lex in ('known','novel'):
        ds=[read(ROOT/f'{s}-{lex}.json')['scores'] for s in SEEDS]
        result['intervention'][lex]={k:[int(x[:,:,0].sum()),float(x[:,:,1].mean())] for k in ds[0] for x in [np.array([d[k] for d in ds])]}
        # Shared worlds are the resampling unit; all seeds and both source choices stay together.
        counts=lambda k:np.array([d[k] for d in ds])[:,:,0].reshape(3,96,2).sum((0,2))
        diff=counts('r0_1')-counts('far')
        boots=diff[np.random.default_rng(26441).integers(96,size=(10000,96))].sum(1)
        result['intervention'][lex]['conditional_95pct_gain']=np.percentile(boots,[2.5,97.5]).tolist()
        for arm in dict.fromkeys(('',best,'000')):
            files=[ROOT/('-'.join(['decay',str(s),lex]+([arm] if arm else []))+'.json') for s in SEEDS]
            ds=[read(f) for f in files]
            for pos in ('near','far'):
                a=np.array([d[pos] for d in ds]).reshape(-1,4)
                result['attenuation'][f'{lex}-{arm or "parent"}-{pos}']=[int(np.median(a[:,0])),float(np.median(a[:,2]/a[:,1])),float(a[:,3].max())]
    for prefix in ('test','confirm'):
        by=defaultdict(list)
        for f in sorted(ROOT.glob(prefix+'-*.json')):
            _,seed,tag=f.stem.split('-')
            by[tag].append(read(f))
        for tag,ds in by.items():
            assert len(ds)==3
            result['repairs'][prefix+'-'+tag]={c:np.sum([metric(d[c]) for d in ds],0).tolist() for c in ds[0]}
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2))
    archive=Path('/mnt/data/COG_026_flow_diagnosis.zip')
    files=sorted(list(ROOT.glob('*.json'))+list(ROOT.glob('*.py'))+list(ROOT.glob('*.md'))+list(ROOT.glob('9*-'+best+'.pt')))
    assert len(list(ROOT.glob('dev-*.json')))==24 and len(list(ROOT.glob('9*-'+best+'.pt')))==3
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for f in files:z.write(f,f.name)
        z.writestr('hashes.json',json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
    with zipfile.ZipFile(archive) as z:
        for f,h in json.loads(z.read('hashes.json')).items():assert hashlib.sha256(z.read(f)).hexdigest()==h
        for seed in SEEDS:
            m=build(seed,0)
            m.load_state_dict(torch.load(io.BytesIO(z.read(f'{seed}-{best}.pt')),weights_only=True))
            gold=read(ROOT/f'test-{seed}-{best}.json')['far_novel']
            assert evaluate(m,'match','far',panels()[1][:4],TEST,True)==gold[:4]
    print(json.dumps(result['repairs']))
if __name__=='__main__':
    torch.set_num_threads(1);main()
