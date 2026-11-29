from exp034 import *
from distilledlayer import DistilledFrameLayer
import reglayer033 as teacher_layer
class Positive(FrameModel):
    def __init__(self,seed,cue):
        super().__init__(seed,cue,False);self.layer.__class__=DistilledFrameLayer
@torch.no_grad()
def corpus(seed):
    # Pair teacher/student word roles across renderings, including intermediate words in multiword headers.
    m=base(seed);l=m.m.parent.core.blocks[0];student=FrameModel(seed,False,False);sl=student.layer;sl.collect=True;sl.threshold=2.
    rng=np.random.default_rng(34270+seed);xs=[];ys=[];weights=[]
    for step,(w,n,*_) in enumerate(training(seed+3400)[128:352]):
        src=step%2;pair=words(rng,int(rng.choice((4,6,7,9))),str(rng.choice(('first','middle','last','wide'))))
        texts=[make_rows(w,n,pair,src,'match','near' if step%4==0 else 'far')[j][0] for j in (0,4)]
        captures=[];native=teacher_layer.scan
        def watch(v,g,state=None):
            if v.shape[-1]==1:captures.append((1-g).detach())
            return native(v,g,state)
        try:teacher_layer.scan=watch;m(s.old.ids(texts))
        finally:teacher_layer.scan=native
        teacher=captures[0].squeeze(-1)
        # No named transfer markers in this extra fit; only reference Log and generated ordinary headers.
        word=words(rng,int(rng.integers(3,8)),'wide')[0]
        if word in MARKS:word='Other'
        mark='Log' if step%4==0 else word if step%3 else 'Old '+word.lower()
        altered=[change(t,mark) for t in texts];sl.samples=[];student(s.old.ids(altered))
        for j,(old,t) in enumerate(zip(texts,altered)):
            tok=lambda text:list(re.finditer(r'[A-Za-z]+(?=[^A-Za-z])',text))
            old_tokens=tok(old);new_tokens=tok(t);ix=0;exp=[]
            for r in old_tokens:
                nmark=len(mark.split()) if r.group()=='Log' else 1
                # Only the last word of a header inherits the matched Log comparison.
                for z in range(nmark):exp.append((r.end(),z==nmark-1))
            assert len(exp)==len(new_tokens)
            feats={i:a[j] for i,a in sl.samples};rule=t.index('.',t.index('Rule: '));rev=t.index(pair[src]+':')+len(pair[src])
            for r,(oi,last) in zip(new_tokens,exp):
                i=r.end();xs.append(feats[i]);ys.append([float(i==rule),teacher[j,oi].item() if last else 0.]);weights.append([1+15*(i==rule),1+5*(i==rev)])
    return torch.stack(xs),torch.tensor(ys),torch.tensor(weights)
def fit(seed):
    torch.set_num_threads(1);X,Y,W=corpus(seed);res={}
    for cue in (0,1):
        torch.manual_seed(seed);h=Policy(cue);opt=torch.optim.AdamW(h.parameters(),lr=.006);rng=np.random.default_rng(34527+seed)
        for i in range(800):
            ix=rng.integers(len(Y),size=320);loss=(F.binary_cross_entropy_with_logits(h(X[ix]),Y[ix],reduction='none')*W[ix]).mean()
            opt.zero_grad();loss.backward();opt.step()
        torch.save(h.state_dict(),ROOT/f'positive-{seed}-{cue}.pt')
        m=Positive(seed,cue);m.layer.policy.load_state_dict(h.state_dict())
        with torch.no_grad():res[str(cue)]={k:evaluate(m,read(PREV/'worlds.json')[:8],k) for k in ('Record','Unit')}
    dump(f'positive-dev-{seed}.json',res)
def positive(seed):
    cue=int(read(ROOT/'positive-choice.json')['cue']);m=Positive(seed,cue);m.layer.policy.load_state_dict(torch.load(ROOT/f'positive-{seed}-{cue}.pt',weights_only=True));return m.eval()
@torch.inference_mode()
def check(seed):
    torch.set_num_threads(1);m=positive(seed);ws=read(ROOT/'worlds.json')
    out={k:evaluate(m,ws,k) for k in (*MARKS,'Case','Public record','Local note','New file','Local File')}
    out['freshC']=evaluate(m,third(),'Log');dump(f'positive-test-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(fit,SEEDS));ds=[read(ROOT/f'positive-dev-{s}.json') for s in SEEDS];r={}
        for cue in ('0','1'):
            a=np.array([[d[cue][k] for k in ('Record','Unit')] for d in ds]).sum((0,2));r[cue]=[int(a[:,2].min()),int(a[:,1].min())]
        dump('positive-choice.json',dict(cue=max(r,key=r.get),scores=r));list(ex.map(check,SEEDS))
