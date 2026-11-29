from fit033 import *
from candidate032 import load_candidate032
import time
def data(i):
    return json.loads((ROOT/'worlds.json').read_text())[48*i:48*(i+1)]
@torch.inference_mode()
def run(job):
    torch.set_num_threads(1);seed,tag=job;m=model(seed) if tag=='parent' else load_candidate032(seed) if tag=='broad' else load(seed,tag)
    res={'freshC':evaluate(m,third(),'Log')}
    for i in (0,1):
        records=data(i)
        for k in ('Log','Note','Memo','New fact','Item','Desk','Local file','bare'):
            res[f'{i}-{k}']=evaluate(m,records,k)
    w,n,p=data(0)[0];text=change(make_rows(w,n,p,0,'match','far')[0][0],'Note');x=s.old.ids([text]);z=m(x)
    errs=[]
    for cut in (8,19,46,79):
        _,st=m(x[:,:cut],carry=True);errs.append(float((m(x[:,cut:],state=st)-z[:,cut:]).abs().max()))
    assert max(errs)<.002;res['chunk_error']=max(errs)
    dump(f'test-{seed}-{tag}.json',res)
if __name__=='__main__':
    while not (ROOT/'worlds.json').exists():time.sleep(2)
    with ProcessPoolExecutor(3) as ex:
        for tag in ('parent','broad'):
            list(ex.map(run,[(s,tag) for s in SEEDS]))
        while not (ROOT/'choice.json').exists():time.sleep(2)
        tag=json.loads((ROOT/'choice.json').read_text())['best']
        list(ex.map(run,[(s,tag) for s in SEEDS]))
