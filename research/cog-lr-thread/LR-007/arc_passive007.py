"""Reproduce passive ARC-AGI-1 coverage and exact local-rule baseline.
Use an offline checkout of the pinned public repository; no test feedback.
"""
import argparse,json,itertools,numpy as np
from pathlib import Path
P=Path(__file__).parent
IDS='00576224 09c534e7 0f63c0b9 14754a24 1990f7a8 1da012fc 25094a63 29700607 31d5ba1a 3979b1a8 42918530 48f8583b 505fff84 55059096 5af49b42 62ab2642 67c52801 6f473927 762cd429 7d1f7ee8 8597cfd7 8cb8642d 92e50de0 97239e3d 9c1e755f a57f2f04 ac2e8ecf b15fca0b b9630600 bf699163 c663677b cb227835 d2acf2cb d94c3b52 e1baa8a4 e619ca6e e7a25a18 e9c9d9a1 f3b10344 f9a67cb5'.split()
OFF=[p for p in itertools.product([-1,0,1],repeat=2) if p!=(0,0)]
PAIRS=list(itertools.combinations(OFF,2))
def step(x,g,r):
    a,b=PAIRS[g];k=4*np.roll(x,a,(-2,-1))+2*x+np.roll(x,b,(-2,-1));return ((np.asarray(r)[...,None,None]>>k)&1).astype('uint8')
def evolve(x,g,r,d):
    for _ in range(d):x=step(x,g,r)
    return x
def solve(t,id):
    palette=sorted({v for g in [x['input'] for x in t['train']+t['test']]+[x['output'] for x in t['train']] for row in g for v in row});eligible=len(palette)==2 and all(np.shape(x['input'])==np.shape(x['output']) for x in t['train']);out={'id':id,'palette':palette,'eligible':eligible,'test_pairs':len(t['test']),'identity':all(x['input']==x['output'] for x in t['test']),'first_fits':None,'consistent':None,'pass1':False,'pass2':False};
    if not eligible:return out
    def bits(g):return (np.array(g)==palette[1]).astype('uint8')
    a=[(bits(x['input']),bits(x['output'])) for x in t['train']];h=[];first=0
    for g in range(28):
        rules=np.arange(256);z=np.broadcast_to(a[0][0],(256,*a[0][0].shape)).copy()
        for d in range(1,9):
            z=step(z,g,rules);rr=rules[(z==a[0][1]).all((-1,-2))];first+=len(rr)
            for x,y in a[1:]:
                if not len(rr):break
                zz=evolve(np.broadcast_to(x,(len(rr),*x.shape)).copy(),g,rr,d);rr=rr[(zz==y).all((-1,-2))]
            h.extend((g,int(r),d) for r in rr)
    out['first_fits']=int(first);out['consistent']=len(h);out['examined']=57344
    hits1=[];hits2=[]
    for t in t['test']:
        x=bits(t['input']);choices={}
        for g,r,d in h:
            z=evolve(x,g,r,d);key=z.tobytes();choices[key]=choices.get(key,0)+1
        predictions=[np.array(palette)[np.frombuffer(k,dtype='uint8').reshape(x.shape)].tolist() for k in sorted(choices,key=lambda k:-choices[k])[:2]] or [t['input']]
        hits1.append(predictions[0]==t['output']);hits2.append(t['output'] in predictions)
    out['pass1']=all(hits1);out['pass2']=all(hits2);return out
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('evaluation_dir',type=Path);a=ap.parse_args();rows=[solve(json.loads((a.evaluation_dir/(id+'.json')).read_text()),id) for id in IDS];print(json.dumps(rows,indent=2))
