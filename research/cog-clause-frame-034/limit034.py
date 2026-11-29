from gain034 import *
from limitedlayer import LimitedGainLayer
ARMS=[(.02,.1,1.),(.05,.1,1.),(.1,.1,1.),(.2,.1,1.),(.1,.3,.75),(.2,.3,.75),(.35,.1,.75),(.35,.3,.5)]
def limited(seed,arm):
    m=load_gain(seed);m.layer.__class__=LimitedGainLayer;m.layer.low,m.layer.min_diff,m.layer.blend=arm;return m
def tag(a):return '_'.join(map(str,a))
@torch.inference_mode()
def screen(seed):
    torch.set_num_threads(1);ds=read(PREV/'worlds.json')[:12];out={}
    for a in [None,*ARMS]:
        m=base(seed) if a is None else limited(seed,a)
        out['base' if a is None else tag(a)]={k:evaluate(m,ds,k) for k in ('Log','Book','List','New tag')}
    dump(f'limit-dev-{seed}.json',out)
@torch.inference_mode()
def test(seed):
    torch.set_num_threads(1);a=list(map(float,read(ROOT/'limit-choice.json')['best'].split('_')));m=limited(seed,a);out={}
    for name in ('worlds','panel2'):
        out[name]={k:evaluate(m,read(ROOT/f'{name}.json'),k) for k in (*MARKS,'Case','Public record')}
    out['freshC']=evaluate(m,third(),'Log')
    w,n,p=read(ROOT/'panel2.json')[0];x=s.old.ids([change(make_rows(w,n,p,0,'match','far')[0][0],'Local file')]);z=m(x);_,st=m(x[:,:57],carry=True);err=(z[:,57:]-m(x[:,57:],state=st)).abs().max().item();assert err<.002;out['chunk']=err
    dump(f'limit-test-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(screen,SEEDS));ds=[read(ROOT/f'limit-dev-{s}.json') for s in SEEDS];scores={}
        b=np.array([d['base']['Log'] for d in ds]).sum((0,1))
        for a in ARMS:
            k=tag(a);v=np.array([[d[k][m] for m in ('Log','Book','List','New tag')] for d in ds]).sum((0,2))
            scores[k]=[int(v[0,1]>=b[1] and v[0,2]>=b[2]),int(v[1:,1].min()),int(v[1:,2].sum()),int(v[0,1])]
        dump('limit-choice.json',dict(best=max(scores,key=scores.get),scores=scores));list(ex.map(test,SEEDS))
