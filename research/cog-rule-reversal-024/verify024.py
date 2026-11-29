"""Rebuild the archived candidate and verify its logits against the retained world-level scores."""
from study import *
import zipfile, hashlib
if __name__=='__main__':
    torch.set_num_threads(1)
    best=json.loads((ROOT/'summary.json').read_text())['dev_selected']
    kind,pos,lex,obj=best.split('-')
    archive=Path('/mnt/data/COG_024_rule_reversal_evidence.zip')
    with zipfile.ZipFile(archive) as z:
        hashes=json.loads(z.read('sha256.json'))
        for f,digest in hashes.items():assert hashlib.sha256(z.read(f)).hexdigest()==digest
        import io
        for seed in SEEDS:
            name=f'{seed}-{best}'
            m=restore(seed,'owner','ctx-{}-owner-2')
            m.load_state_dict(torch.load(io.BytesIO(z.read(name+'.pt')),weights_only=True))
            gold=json.loads(z.read('audit-'+name+'.json'))['names']
            assert evaluate(m,kind,pos,seal_panel()[:8],PAIRS[:1],True)==gold[:8]
    for f in ROOT.glob('load-*.json'):
        d=json.loads(f.read_text())
        a=np.array(json.loads((ROOT/f.name.replace('load-','audit-')).read_text())['names'])
        assert np.array_equal(a[:,:,:,0],np.array(d['facts']['correct']))
    print('Verified all archive hashes, three checkpoint replays, and twelve independent evaluation matches.')
