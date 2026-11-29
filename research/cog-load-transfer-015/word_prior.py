"""Fit unlabelled distributional word features on WikiText training documents only."""
import os,re,json,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
BUCKETS=32749
def word_id(word):
    h=0
    for b in word[-12:]:h=(31*h+b)%BUCKETS
    return h
def run(root,out):
    offsets=np.load(root/"train_offsets.npy");lens=np.diff(offsets)
    def docs():
        with (root/"train.bin").open("rb") as f:
            for j,n in enumerate(lens):
                if j%4==0:yield re.findall(rb"[a-z]+",f.read(int(n)).lower())
                else:f.seek(int(n),1)
    freq=Counter()
    for seq in docs():freq.update(seq)
    tids={w:word_id(w) for w in freq}
    contexts={w:i for i,(w,n) in enumerate(freq.most_common(512))}
    counts=np.zeros((BUCKETS,512),dtype=np.float32)
    for seq in docs():
        t=np.fromiter((tids[w] for w in seq),dtype=np.int32,count=len(seq))
        c=np.fromiter((contexts.get(w,-1) for w in seq),dtype=np.int32,count=len(seq))
        for d in (1,2,3,4):
            for a,b in ((t[d:],c[:-d]),(t[:-d],c[d:])):
                keep=b>=0;np.add.at(counts,(a[keep],b[keep]),1)
    prior=counts.sum(0);prior/=prior.sum()
    totals=counts.sum(1)
    counts=np.maximum(np.log((counts+1)/(totals[:,None]*prior+1)),0)*np.sqrt(counts/(counts+8))
    cov=counts.T@counts
    _,v=np.linalg.eigh(cov);z=counts@v[:,-32:]
    z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-7);z[totals<32]=0
    np.save(out/"word_vectors.npy",z)
    (out/"word_prior.json").write_text(json.dumps(dict(corpus_hash=hashlib.sha256((root/"manifest.json").read_bytes()).hexdigest(),tokens=sum(freq.values()),buckets=BUCKETS,nonzero=int((totals>=32).sum()),digest=hashlib.sha256((out/"word_vectors.npy").read_bytes()).hexdigest())))
if __name__=="__main__":run(Path(os.environ.get("COG_CORPUS","trace_corpus")),Path(__file__).resolve().parent)
