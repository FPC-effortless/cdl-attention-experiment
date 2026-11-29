from exp034 import *
import panels033
from candidate032 import load_candidate032
def worlds():
    extra=read(PREV/'worlds.json')+panel()
    for seed in SEEDS:extra.extend((w,n,None) for w,n,*_ in training(seed+3400)[:128])
    panels033.dump=lambda name,d:dump(name,d)
    panels033.write('worlds.json',seed_value=34703,exclude=extra,size=48)
@torch.inference_mode()
def grade(seed):
    torch.set_num_threads(1);new=read(ROOT/'worlds.json');choice=read(ROOT/'choice.json');out={}
    for hold in MARKS:
        m=loaded(seed,hold,choice[hold]);out['omit '+hold]={hold:evaluate(m,new,hold)}
    for label,m in [('parent',base(seed)),('broad',load_candidate032(seed)),('pooled',loaded(seed,'ALL',choice['ALL']))]:
        out[label]={k:evaluate(m,new,k) for k in (*MARKS,'Case','Public record','Local note','New file','Local File')}
        out[label]['freshC']=evaluate(m,third(),'Log')
    m=loaded(seed,'ALL',choice['ALL']);w,n,p=new[0];x=s.old.ids([change(make_rows(w,n,p,0,'match','far')[0][0],'Local file')])
    z=m(x);errs=[]
    for cut in (3,8,17,42,71):
        _,st=m(x[:,:cut],carry=True);errs.append(float((m(x[:,cut:],state=st)-z[:,cut:]).abs().max()))
    assert max(errs)<.002
    out['chunk']=max(errs);dump(f'test-{seed}.json',out)
if __name__=='__main__':
    worlds()
    while not (ROOT/'choice.json').exists():time.sleep(2)
    with ProcessPoolExecutor(3) as ex:list(ex.map(grade,SEEDS))
