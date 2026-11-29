from pathlib import Path
import sys,itertools,json,math
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cog-write-diagnosis-028'))
from held028 import load,training,make_rows,optimizer,SEEDS,torch,np,F,s,cases,evaluate
def words(rng,length,pos):
    a=''.join(rng.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ' if i==0 else 'abcdefghijklmnopqrstuvwxyz')) for i in range(length))
    if pos=='wide':
        b=''.join(rng.choice(list(('ABCDEFGHIJKLMNOPQRSTUVWXYZ' if i==0 else 'abcdefghijklmnopqrstuvwxyz').replace(v,''))) for i,v in enumerate(a))
    else:
        i={'first':0,'middle':length//2,'last':length-1}[pos]
        b=a[:i]+rng.choice(list(('ABCDEFGHIJKLMNOPQRSTUVWXYZ' if i==0 else 'abcdefghijklmnopqrstuvwxyz').replace(a[i],'')))+a[i+1:]
    return a,b
def setup(seed,sharp):
    m=load(seed,'c11');l=m.parent.core.blocks[0]
    if sharp:
        with torch.no_grad():l.conf_scale.fill_(math.log(30));l.conf_threshold.fill_(math.atanh(.95))
    return m
def score(m,ws,base,settings):
    out={}
    for length,pos in settings:
        rng=np.random.default_rng(base);ps=[words(rng,length,pos) for _ in ws]
        flags=[]
        for j in range(0,len(ws),4):flags.extend(evaluate(m,'match','far',ws[j:j+4],ps[j:j+4],True))
        out[f'{length}-{pos}']=flags
    return out
def fit(job):
    seed,code,n=job;sharp,hard,margin=map(int,code)
    m=setup(seed,sharp);l=m.parent.core.blocks[0];l.capture_gain=True;opt=optimizer(m)
    rng=np.random.default_rng(seed+29919)
    for step,(w,ns,_,u,v,q) in enumerate(training(seed+2900)[:n]):
        length=int(rng.choice((4,5,6,7)));position=rng.choice(('first','middle','last'));pair=words(rng,length,position if hard and u<.75 else 'wide')
        pos='far' if v<.65 else 'near'
        rows=[g[j] for src in (0,1) for g in [make_rows(w,ns,pair,src,'match',pos)] for j in (0,q,4,4+q)]
        m.train();z,y=s.old.forward(m,rows);gap=(z[:,y[0]]-z[:,y[2]]).reshape(2,4)
        dig=[t.index(':',t.index(pair[i//4]+':')+length+1)+1 for i,(t,_) in enumerate(rows)]
        gain=l.logit_trace[torch.arange(8),dig].reshape(2,4)
        loss=F.cross_entropy(z,y)+.25*F.softplus(2.-(gap[:,0]-gap[:,2])).mean()+.25*(F.softplus(2.-gain[:,0])+F.softplus(2.+gain[:,2])).mean()
        if margin:
            ids=torch.tensor([list(a.encode()) for a in pair])
            keys=F.normalize(l.encoder(m.parent.core.emb(ids)),dim=-1)
            keys=F.normalize(sum(keys[:,i].roll(i,-1) for i in range(length)),dim=-1)
            loss=loss+2*F.relu((keys[0]*keys[1]).sum()-.65)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    l.capture_gain=False;m.eval();tag=f'{seed}-{code}-{n}'
    torch.save(m.state_dict(),ROOT/(tag+'.pt'))
    d=score(m,cases()[0][:12],29311,[(7,'first'),(7,'middle'),(4,'wide')])
    (ROOT/(tag+'.json')).write_text(json.dumps(d,separators=(',',':')))
def select():
    scores={}
    for bits in itertools.product('01',repeat=3):
        code=''.join(bits)
        a=[np.array(json.loads((ROOT/f'{seed}-{code}-64.json').read_text())[k]) for seed in SEEDS for k in ('7-first','7-middle')]
        scores[code]=[int(sum(x.all((1,2,3)).sum() for x in a)),int(sum(x[:,:,:,0].all(2).sum() for x in a))]
    win=max(scores,key=scores.get)
    (ROOT/'selection.json').write_text(json.dumps(dict(best=win,scores=scores)))
    return win
def test(job):
    seed,code=job;m=setup(seed,int(code[0]) if code!='parent' else 0)
    if code!='parent':m.load_state_dict(torch.load(ROOT/f'{seed}-{code}-256.pt',weights_only=True))
    settings=list(itertools.product((4,7,9),('first','middle','last','wide')))
    d=score(m,cases()[0][12:],29417,settings)
    (ROOT/f'test-{seed}-{code}.json').write_text(json.dumps(d,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(5) as ex:
        list(ex.map(fit,[(s,''.join(b),64) for b in itertools.product('01',repeat=3) for s in SEEDS]))
        best=select();codes=sorted(set((best,'000','010','111')))
        list(ex.map(fit,[(s,c,256) for c in codes for s in SEEDS]))
        list(ex.map(test,itertools.product(SEEDS,['parent']+codes)))
