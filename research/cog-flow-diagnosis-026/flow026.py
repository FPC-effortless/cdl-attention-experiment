"""Transport paired rule effects at a shared source boundary in frozen COG models."""
import sys,json,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cog-rule-learning-025'))
from learn025 import build,panels,SEEDS,BASE,TEST,make_rows,s,torch,np
STAGES=ROOT.parent/'cog-rule-learning-025'
@torch.inference_mode()
def run(job):
    seed,lex=job;m=build(seed,0)
    m.load_state_dict(torch.load(STAGES/f'long-{seed}-000-fresh-640.pt',weights_only=True));m.eval()
    records=panels()[1];out={};tele={}
    for j in range(0,len(records),8):
        versions={};y=[];old=[];new=[]
        for pos in ('near','far'):
            texts=[];boundary=[]
            for i,(w,ns) in enumerate(records[j:j+8],j):
                pair=BASE if lex=='known' else TEST[i%len(TEST)]
                for src in (0,1):
                    rows=make_rows(w,ns,pair,src,'match',pos)
                    for q in (0,4):
                        txt,label=rows[q];texts.append(txt)
                        boundary.append(txt.index(pair[src]+':')+5)
                        if pos=='near':
                            y.append(label);old.append(48+int(w[1][w[2]]));new.append(48+w[3])
            assert len(set(boundary))==1
            x=s.old.ids(texts);b=boundary[0]
            _,state=m(x[:,:b],carry=True)
            versions[pos]=(state,x[:,b:])
        near,tail=versions['near'];far,tail2=versions['far']
        assert torch.equal(tail,tail2) and torch.equal(near[1],far[1])
        def centered(x):
            return (x-x.reshape(-1,2,*x.shape[1:]).flip(1).reshape_as(x))/2
        def score(tag,state):
            z=m(tail,state=state)[:,-1]
            idx=torch.arange(len(y));correct=z.argmax(1)==torch.tensor(y)
            gap=(z[idx,new]-z[idx,old]).reshape(-1,2)
            out.setdefault(tag,[]).extend(torch.stack([correct.reshape(-1,2).all(1),gap[:,0]-gap[:,1]],1).tolist())
        score('near',near);score('far',far)
        for mask in ('both','r','bank','layer0','layer1','r0','except_r0','remove_near_r0'):
            for scale in (1,-1,0):
                layers=[]
                for l,(nf,ff) in enumerate(zip(near[0],far[0])):
                    vals=[]
                    for k,(n,f) in enumerate(zip(nf,ff)):
                        active=mask in ('both',('r','bank')[k],f'layer{l}') or (mask=='r0' and l==0 and k==0) or (mask=='except_r0' and (l,k)!=(0,0))
                        if active:
                            value=f-centered(f)+scale*centered(n)
                        else:value=f
                        if mask=='remove_near_r0':value=n-centered(n)+scale*centered(f) if (l,k)==(0,0) else n
                        vals.append(value)
                        if mask=='both' and scale==1:
                            for name,state in [('near',n),('far',f)]:
                                tele.setdefault(f'{name}_L{l}_{k}',[]).extend(centered(state).flatten(1).norm(dim=1)[::2].tolist())
                    layers.append(tuple(vals))
                score(f'{mask}_{scale}',(layers,*far[1:]))
    (ROOT/f'{seed}-{lex}.json').write_text(json.dumps(dict(scores=out,norms=tele),separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as pool:list(pool.map(run,itertools.product(SEEDS,('known','novel'))))
