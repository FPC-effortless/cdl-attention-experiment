"""Reimplement the deterministic synthetic MQAR generator; verify original array digests."""
import numpy as np, hashlib, json
from pathlib import Path
HERE=Path(__file__).resolve().parent

def digest(a):return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()
def build(n,seed):
    rng=np.random.RandomState(seed)
    keys=np.stack([rng.choice(np.arange(1,4096),4,replace=False) for _ in range(n)])
    values=np.stack([rng.choice(np.arange(4096,8192),4,replace=False) for _ in range(n)])
    weight=np.arange(1,29)**(-.99)*.01
    q=8+2*np.stack([rng.choice(28,4,replace=False,p=weight/weight.sum()) for _ in range(n)])
    x=np.zeros((n,64),np.int64);y=np.full_like(x,-100)
    x[:,:8:2]=keys;x[:,1:8:2]=values
    x[np.arange(n)[:,None],q]=keys;y[np.arange(n)[:,None],q]=values
    return x,y,q

def swap(x,y,q):
    a=x.copy();b=y.copy();a[:,[1,3]]=x[:,[3,1]];b[np.arange(len(x))[:,None],q[:,:2]]=y[np.arange(len(x))[:,None],q[:,[1,0]]]
    return a,b

def load(panel):
    c=json.loads((HERE/'CORPUS.json').read_text())['panels'][panel]
    d=build(c['count'],c['seed']);assert tuple(map(digest,d))==tuple(c[k] for k in ('x','y','query_positions')),panel
    return d

def interpret(x):
    bank={int(x[p]):int(x[p+1]) for p in range(0,8,2)};return np.asarray([bank[int(v)] for v in x[8:] if v!=0])

def verify(x,y,q):
    assert np.all((y!=-100).sum(1)==4)
    a,b=swap(x,y,q);assert np.all((a!=x).sum(1)==2) and np.all((b!=y).sum(1)==2)
    for xx,yy in ((x,y),(a,b)):
        assert np.array_equal(np.stack([interpret(row) for row in xx]),yy[yy!=-100].reshape(-1,4))
    assert all(np.array_equal(v,w) for v,w in zip((x,y),swap(a,b,q)))
