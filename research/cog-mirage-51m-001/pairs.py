"""Manifest qualification and real-caption data loading.
Images and captions must originate from documented real datasets.
This checks exact content, not near-duplicate/semantic contamination or legal rights.
"""
import argparse,hashlib,json,sqlite3
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

def sha_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def record(line,root):
    r=json.loads(line)
    for k in ('image','caption','sha256','source','source_id','license'):
        if not isinstance(r.get(k),str) or not r[k].strip():raise ValueError('missing '+k)
    p=(root/r['image']).resolve()
    if Path(r['image']).is_absolute() or root not in p.parents:raise ValueError('image outside data root')
    if len(r['sha256'])!=64 or any(c not in '0123456789abcdef' for c in r['sha256']):raise ValueError('invalid SHA')
    return r,p

def audit(root,train,dev,out):
    root=root.resolve();out.parent.mkdir(parents=True,exist_ok=True)
    dbpath=out.with_suffix('.sqlite')
    if dbpath.exists():raise FileExistsError(dbpath)
    db=sqlite3.connect(dbpath);db.execute('CREATE TABLE images (sha TEXT PRIMARY KEY, split TEXT, bytes INT)')
    result={'scope':'exact-file and metadata audit; near duplicates, rights and semantic contamination require separate review','splits':{}}
    try:
        for name,path in [('train',train),('dev',dev)]:
            n=unique=dup=caption_bytes=image_bytes=0;sources={}
            with path.open('rb') as f:
                for line in f:
                    r,p=record(line,root);actual=sha_file(p)
                    if actual!=r['sha256']:raise ValueError('image content digest mismatch: '+str(p))
                    with Image.open(p) as im:im.verify()
                    row=db.execute('SELECT split FROM images WHERE sha=?',(actual,)).fetchone()
                    if row and row[0]!=name:raise ValueError('exact image contamination across train/dev')
                    if row:dup+=1
                    else:
                        db.execute('INSERT INTO images VALUES (?,?,?)',(actual,name,p.stat().st_size));unique+=1;image_bytes+=p.stat().st_size
                    n+=1;caption_bytes+=len(r['caption'].encode('utf-8'));sources[r['source']]=sources.get(r['source'],0)+1
                    if n%10000==0:db.commit()
            if not n:raise ValueError('empty '+name)
            db.commit();result['splits'][name]={'manifest_sha256':sha_file(path),'records':n,'unique_image_contents':unique,'repeat_image_records':dup,'unique_encoded_image_bytes':image_bytes,'caption_utf8_bytes':caption_bytes,'sources':sources}
        out.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    finally:db.close()

class Pairs(Dataset):
    def __init__(self,root,manifest,max_bytes):
        self.root=Path(root).resolve();self.manifest=Path(manifest);self.limit=max_bytes
        offsets=[]
        with self.manifest.open('rb') as f:
            while True:
                p=f.tell();line=f.readline()
                if not line:break
                offsets.append(p)
        self.offsets=np.asarray(offsets,dtype=np.int64)
        if not len(offsets):raise ValueError('empty manifest')
    def __len__(self):return len(self.offsets)
    def __getitem__(self,i):
        with self.manifest.open('rb') as f:f.seek(int(self.offsets[i]));r,p=record(f.readline(),self.root)
        with Image.open(p) as im:x=(TF.to_tensor(TF.resize(im.convert('RGB'),[512,512],antialias=True))-.5)/.5
        b=r['caption'].encode('utf-8')
        # No partial UTF-8 characters; explicit truncation count.
        cut=b[:self.limit].decode('utf-8',errors='ignore').encode('utf-8')
        seq=torch.tensor([256,*cut,257],dtype=torch.long)
        return x,seq,int(i),len(b),len(cut)
def collate(rows):
    x,seq,idx,raw,used=zip(*rows);t=max(len(s)-1 for s in seq)
    inp=torch.full((len(seq),t),256,dtype=torch.long);target=torch.full_like(inp,-100)
    for i,s in enumerate(seq):inp[i,:len(s)-1]=s[:-1];target[i,:len(s)-1]=s[1:]
    return torch.stack(x),inp,target,list(idx),sum(raw),sum(used)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--train',type=Path,required=True);p.add_argument('--dev',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.root,a.train,a.dev,a.out)
