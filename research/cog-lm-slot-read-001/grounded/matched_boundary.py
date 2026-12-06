"""Apply exactly the same whitespace boundary variant to the two existing 17M models."""
import argparse, hashlib, io, json, re, zipfile
from pathlib import Path
import torch
from native_evidence import panel, WORD, FOUNDATION, WEIGHTS
import grounded_train as g
import tri_parent as tri

P={
'cog':'a14d8d9c5e8ebbf62595c5c4a92689a90d2d02abc8bd9b443a80eaffb89e9a48',
'attention':'c33e25bb0fc5c1d4fc5e77e478cba57633daa7e33c8ed0a6b34f87aba0b94e6b'
}
@torch.inference_mode()
def exact(m, raw, target, dev):
    z,s=m(g.enc([raw],dev),carry=True)
    out=bytearray()
    for j in range(len(target)+1):
        v=z[:,-1].argmax(-1,keepdim=True)
        byte=int(v.item())
        if byte>255:break
        out.append(byte)
        if j<len(target) and byte!=target[j]:break
        if j<len(target):z,s=m(v,state=s,carry=True)
    got=bytes(out)
    return got.startswith(target) and not re.match(WORD,got[len(target):])

def main(a):
    torch.set_num_threads(a.threads)
    pairs=panel(a.dev)
    cohort=g.digest(''.join(row[0] for row in pairs).encode())
    assert cohort=='4b5f068e47736af0028ffaabf3f5e970ce1e17243775e79756e1dbc5545377ab'
    a.out.mkdir(exist_ok=True,parents=True)
    for arm,l in [('cog','H'),('attention','A')]:
        f=a.weights/f'FOUNDATION-1800-{arm}-inference.zip'
        assert g.sha(f)==P[arm]
        with zipfile.ZipFile(f) as z:
            meta=json.loads(z.read('PROVENANCE.json')); raw=z.read(arm+'-inference.pt')
        assert meta['original_sha256']==WEIGHTS[arm] and g.digest(raw)==meta['export_sha256']
        ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        assert (ck['arm'],ck['step'],ck['meta']['code'])==(arm,1800,FOUNDATION)
        m=tri.build('17m',l*12,9301)
        m.load_state_dict(ck['model'],strict=True); del ck,raw
        m.to(a.device).eval()
        rows=[]; shifted=0
        for i,(cid,title,span,conditions) in enumerate(pairs):
            if all(raw.endswith(b' ') for raw in conditions.values()):
                conditions={k:raw[:-1] for k,raw in conditions.items()}; span=b' '+span; shifted+=1
            rows.append(dict(id=cid,article=g.digest(title.encode()),scores={k:{'exact':exact(m,raw,span,a.device)} for k,raw in conditions.items()}))
            if i%40==0:print(arm,i+1,len(pairs),flush=True)
        out=dict(model=arm,prompt_mode='word_boundary_aligned',checkpoint_sha256=WEIGHTS[arm],export_archive_sha256=P[arm],shifted=shifted,panel_sha256=cohort,n=len(rows),exact={k:sum(r['scores'][k]['exact'] for r in rows) for k in ('full','foil','local')},rows=rows)
        g.put(a.out/f'{arm}.json',out)
        print('RESULT',json.dumps({k:v for k,v in out.items() if k!='rows'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dev',type=Path,default=Path('dev-v1.1.json'))
    p.add_argument('--out',type=Path,default=Path('boundary-control'))
    p.add_argument('--weights',type=Path,default=Path('.'))
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    main(p.parse_args())
