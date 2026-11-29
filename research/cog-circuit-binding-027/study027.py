import sys,itertools,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'cog-flow-diagnosis-026'
sys.path.insert(0,str(PREV))
from independent026 import panel as older_panel
from learn025 import build,training,update,optimizer,panels,measure,DEV,TEST,SEEDS,torch,np
from circuit import CircuitLayer,D

def model(seed,code):
    m=build(seed,0)
    m.load_state_dict(torch.load(PREV/f'{seed}-110.pt',weights_only=True))
    if code=='native':return m
    torch.manual_seed(2700+seed)
    layer=m.parent.core.blocks[0];layer.__class__=CircuitLayer
    layer.sparse,layer.hold,layer.compare=map(int,code)
    nn=torch.nn
    layer.encoder=nn.Linear(D,16,bias=False)
    layer.load_key=nn.Linear(D,1)
    layer.sample_match=nn.Linear(D,1)
    layer.linear_match=nn.Linear(32,1)
    layer.strength=nn.Parameter(torch.tensor(1.))
    layer.register_buffer('expansion',torch.randn(24,48)/24**.5)
    return m

def fit(job):
    seed,code=job;m=model(seed,code);opt=optimizer(m)
    for record in training(seed+2700)[:128]:update(m,opt,record,(1,1,0))
    torch.save(m.state_dict(),ROOT/f'{seed}-{code}.pt')
    result=measure(m,panels()[0],DEV)
    (ROOT/f'dev-{seed}-{code}.json').write_text(json.dumps(result,separators=(',',':')))

def choose():
    codes=[''.join(c) for c in itertools.product('01',repeat=3)]
    scores={}
    for code in codes:
        data=[json.loads((ROOT/f'dev-{s}-{code}.json').read_text()) for s in SEEDS]
        arrays=[np.array(d[k],bool) for d in data for k in ('near_novel','far_novel')]
        scores[code]=[int(sum(a.all((1,2,3)).sum() for a in arrays)),int(sum(a[:,:,:,0].all((1,2)).sum() for a in arrays)),int(sum(a[:,:,:,0].all(2).sum() for a in arrays))]
    best=max(codes,key=scores.get)
    (ROOT/'selection.json').write_text(json.dumps(dict(best=best,scores=scores)))
    return best

def restore(seed,code):
    m=model(seed,code)
    m.load_state_dict(torch.load(ROOT/f'{seed}-{code}.pt',weights_only=True))
    return m.eval()

def confirm(job):
    seed,code=job;m=restore(seed,code)
    d=measure(m,panels()[1],TEST)
    (ROOT/f'test-{seed}-{code}.json').write_text(json.dumps(d,separators=(',',':')))

if __name__=='__main__':
    torch.set_num_threads(1)
    codes=['native']+[''.join(c) for c in itertools.product('01',repeat=3)]
    with ProcessPoolExecutor(5) as ex:
        list(ex.map(fit,[(s,c) for c in codes for s in SEEDS]))
        best=choose()
        list(ex.map(confirm,[(s,c) for c in sorted(set(['native','000','001','010','100','111',best])) for s in SEEDS]))
