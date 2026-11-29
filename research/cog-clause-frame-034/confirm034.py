"""Second independent panel, plus changed rule positions and unseen marker phrases."""
from residual034 import *
from candidate032 import load_candidate032
from positive034 import positive
import panels033
def panel2():
    extra=read(PREV/'worlds.json')+panel()+read(ROOT/'worlds.json')
    for seed in SEEDS:extra.extend((w,n,None) for w,n,*_ in training(seed+3400)[:352])
    panels033.dump=lambda name,d:dump(name,d)
    panels033.write('panel2.json',seed_value=34757,exclude=extra,size=48)
@torch.inference_mode()
def assess(job):
    seed,label=job;torch.set_num_threads(1);ws=read(ROOT/'panel2.json')
    m={'parent':lambda:base(seed),'broad':lambda:load_candidate032(seed),'pooled':lambda:loaded(seed,'ALL',read(ROOT/'choice.json')['ALL']),'positive':lambda:positive(seed),'residual':lambda:load_res(seed)}[label]()
    out={k:evaluate(m,ws,k) for k in (*MARKS,'Case','Public record')}
    w,n,p=ws[0];x=s.old.ids([change(make_rows(w,n,p,0,'match','far')[0][0],'Local file')]);z=m(x);err=[]
    for cut in (4,10,19,42,61):
        _,st=m(x[:,:cut],carry=True);err.append(float((m(x[:,cut:],state=st)-z[:,cut:]).abs().max()))
    assert max(err)<.002;out['chunk']=max(err);dump(f'confirm-{seed}-{label}.json',out)
if __name__=='__main__':
    panel2()
    with ProcessPoolExecutor(3) as ex:
        for label in ('parent','broad','pooled','positive','residual'):
            if label=='residual':
                while not (ROOT/'res-choice.json').exists():time.sleep(1)
            list(ex.map(assess,[(s,label) for s in SEEDS]))
