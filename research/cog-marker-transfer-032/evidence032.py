"""Export counts, paired world bootstrap intervals, and a verified evidence bundle."""
from summary032 import *
import zipfile,hashlib
def export():
    main()
    d=json.loads((root/'summary.json').read_text());held=read('full');ld=read('loadtest');g=read('graft')
    d['graft']={k:np.array([s[k] for s in g]).sum(0).tolist() for k in g[0]}
    d['loadblock']=table(read('gate'));d['loadtest']=table(ld)
    du=read('dualtest');d['dualtest']=table(du);d['stress']=table(read('stress'))
    d['dual_paired']={k:compare([{'new':x,'old':y['parent']} for x,y in zip(du,held)],'new','old',k) for k in ('Log','Tag','Note','Memo','bare','freshC')}
    d['load_paired']={k:compare([{'new':x,'old':y['parent']} for x,y in zip(ld,held)],'new','old',k) for k in ('Log','Tag','Note','Memo','bare','freshC')}
    (root/'summary.json').write_text(json.dumps(d,indent=2))
def pack():
    chosen=json.loads((root/'choice.json').read_text())['best']
    p=Path('/mnt/data/COG_032_marker_transfer.zip')
    hashes={}
    with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for f in sorted(root.iterdir()):
            if f.suffix not in ('.py','.json','.md','.pt'):continue
            if f.name.startswith('fit-') and f.suffix=='.pt' and not f.stem.endswith('-'+chosen):continue
            data=f.read_bytes();hashes[f.name]=hashlib.sha256(data).hexdigest();z.writestr(f.name,data)
        z.writestr('SHA256.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(p) as z:assert z.testzip() is None and all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in hashes.items())
    print(p,p.stat().st_size)
if __name__=='__main__':export();pack()
