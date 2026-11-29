"""Fit causal gain prediction against aligned reference writes after correcting register timing."""
from exp034 import *
from gainlayer import GainLayer
import reglayer033
def setup(seed,blend):
    m=loaded(seed,'ALL',read(ROOT/'choice.json')['ALL']);l=m.layer;l.__class__=GainLayer
    l.gain_head=nn.Sequential(nn.Linear(20,32),nn.Tanh(),nn.Linear(32,1));l.blend=blend;l.record_gain=False;l.correct_gain=True
    return m
@torch.inference_mode()
def corpus(seed):
    student=setup(seed,1.);l=student.layer;l.record_gain=True;l.correct_gain=False;teacher=base(seed)
    rng=np.random.default_rng(seed+34516);xs=[];ys=[];ws=[]
    for i,(w,n,*_) in enumerate(training(seed+3400)[:320]):
        src=i%2;p=words(rng,int(rng.choice((4,6,7,9))),str(rng.choice(('first','middle','last','wide'))))
        raw=[make_rows(w,n,p,src,'match','near' if i%3==0 else 'far')[j][0] for j in (0,4)]
        novel=words(rng,int(rng.integers(3,9)),'wide')[0]
        if novel in MARKS:novel='Book'
        marker='Log' if i%5==0 else novel if i%3 else 'Other '+novel.lower();txt=[change(t,marker) for t in raw]
        teacher_g=[];native=reglayer033.delta
        def capture(k,v,q,g,state):teacher_g.append(g);return native(k,v,q,g,state)
        try:
            reglayer033.delta=capture;teacher(s.old.ids(raw))
        finally:reglayer033.delta=native
        student(s.old.ids(txt));ab,_=l.data_gain
        for j,t in enumerate(txt):
            a=[k for k,c in enumerate(t) if c.isdigit()];b=[k for k,c in enumerate(raw[j]) if c.isdigit()]
            for ii,(a0,b0) in enumerate(zip(a,b)):
                xs.append(ab[j,a0]);ys.append(float(teacher_g[0][j,b0]));ws.append(1. if ii!=2 else 2.)
            # At every other active position encourage keeping the native effective gain.
            for k in (i for i in range(len(t)) if not t[i].isdigit() and ab[j,i,-1]>.5):
                xs.append(ab[j,k]);ys.append(float(ab[j,k,-2]));ws.append(.25)
    return torch.stack(xs),torch.tensor(ys),torch.tensor(ws)
def fit(seed):
    torch.set_num_threads(1);x,y,w=corpus(seed);x=x.clone();y=y.clone();w=w.clone();torch.manual_seed(seed)
    m=setup(seed,1.);opt=torch.optim.AdamW(m.layer.gain_head.parameters(),lr=.005);rng=np.random.default_rng(34517+seed)
    for i in range(650):
        ix=rng.integers(len(y),size=256);z=m.layer.gain_head(x[ix]).squeeze(-1);loss=(F.binary_cross_entropy_with_logits(z,y[ix],reduction='none')*w[ix]).mean()
        opt.zero_grad();loss.backward();opt.step()
    torch.save(m.layer.gain_head.state_dict(),ROOT/f'gain-{seed}.pt');res={}
    with torch.no_grad():
        for b in (.25,.5,.75,1.):
            m.layer.blend=b;res[str(b)]={k:evaluate(m,read(PREV/'worlds.json')[:12],k) for k in ('Book','List','New tag','Log')}
    dump(f'gain-dev-{seed}.json',res)
def load_gain(seed):
    b=float(read(ROOT/'gain-choice.json')['best']);m=setup(seed,b);m.layer.gain_head.load_state_dict(torch.load(ROOT/f'gain-{seed}.pt',weights_only=True));return m.eval()
@torch.inference_mode()
def test(seed):
    torch.set_num_threads(1);m=load_gain(seed);out={}
    for name in ('worlds','panel2'):
        records=read(ROOT/f'{name}.json')
        out[name]={k:evaluate(m,records,k) for k in (*MARKS,'Case','Public record')}
    out['freshC']=evaluate(m,third(),'Log')
    w,n,p=records[0];x=s.old.ids([change(make_rows(w,n,p,0,'match','far')[0][0],'Local file')]);z=m(x);_,st=m(x[:,:57],carry=True);err=(z[:,57:]-m(x[:,57:],state=st)).abs().max().item();assert err<.002;out['chunk']=err
    dump(f'gain-test-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(fit,SEEDS));ds=[read(ROOT/f'gain-dev-{s}.json') for s in SEEDS];scores={}
        for k in ds[0]:
            a=np.array([[d[k][m] for m in ('Book','List','New tag','Log')] for d in ds]).sum((0,2));scores[k]=[int(a[:,2].min()),int(a[:,1].min()),int(a[:,2].sum())]
        dump('gain-choice.json',dict(best=max(scores,key=scores.get),scores=scores));list(ex.map(test,SEEDS))
