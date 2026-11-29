"""Archive the long fact candidate and six prose-mixed checkpoints, then replay the retained models."""
import hashlib,io,zipfile
from report025 import *
from language025 import prose
def main():
    summary=results();arm,mode=choose()
    files=sorted(list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+list(ROOT.glob('*.md')))
    weights=[ROOT/f'long-{seed}-{name(arm)}-{mode}-640.pt' for seed in SEEDS]
    weights.extend(ROOT/f'adapt-{seed}-{w}.pt' for seed in SEEDS for w in (.05,.25))
    assert len(list(ROOT.glob('screen-*.json')))==24 and len(list(ROOT.glob('long-*-640.json')))==15
    assert len(list(ROOT.glob('adapt-*.json')))==9 and len(list(ROOT.glob('test-*.json')))==36
    assert len(list(ROOT.glob('vocab-*.json')))==15
    assert set(summary['checks'])=={'parent',name(arm)+'-'+mode}
    for kind in ('test','adapt','robust','vocab','checks'):
        assert all(len(by)==len(SEEDS) for by in summary[kind].values())
    target=Path('/mnt/data/COG_025_longer_training_evidence.zip')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for f in files+weights:z.write(f,f.name)
        z.writestr('hashes.json',json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files+weights}))
    with zipfile.ZipFile(target) as z:
        hashes=json.loads(z.read('hashes.json'))
        assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in hashes.items())
        for f in weights:
            tag=f.stem;seed=int(tag.split('-')[1])
            model=build(seed,arm[2])
            model.load_state_dict(torch.load(io.BytesIO(z.read(f.name)),weights_only=True))
            gold=read(ROOT/(tag+'.json' if tag.startswith('adapt') else f'test-{seed}-{tag}.json'))['near_novel']
            assert evaluate(model,'match','near',panels()[1][:4],TEST,True)==gold[:4]
    print('Verified nine checkpoint replays and',len(hashes),'file hashes.')
if __name__=='__main__':
    torch.set_num_threads(1);main()
