"""Explicit Fresh C calibration, followed by an untouched, third 48-world panel."""
from guard033 import *
from paired033 import load_pair
from panels033 import write
@torch.inference_mode()
def cal(seed):
    torch.set_num_threads(1);base=json.loads((ROOT/'bchoice.json').read_text())['best'];out={}
    for t in (.1,.2,.3,.4,.5,.6):
        m=Guard(seed,base,t);out[str(t)]={'freshC':evaluate(m,third(),'Log')}
    dump(f'cal-{seed}.json',out)
@torch.inference_mode()
def check(job):
    seed,tag=job;torch.set_num_threads(1);base=json.loads((ROOT/'bchoice.json').read_text())['best']
    from candidate032 import load_candidate032
    if tag=='parent':m=model(seed)
    elif tag=='broad':m=load_candidate032(seed)
    elif tag.startswith('pair'):m=load_pair(seed,float(tag.split('_')[1]))
    else:m=Guard(seed,base,float(tag.split(':')[1]))
    worlds=json.loads((ROOT/'third-panel.json').read_text());out={}
    for k in ('Log','Note','Memo','New fact','Item','Desk','Local file'):
        out[k]=evaluate(m,worlds,k)
    out['freshC']=evaluate(m,third(),'Log')
    w,n,p=worlds[0];x=s.old.ids([change(make_rows(w,n,p,0,'match','far')[0][0],'Note')]);out['chunk_error']=0.
    for cut in (12,47):
        _,st=m(x[:,:cut],carry=True);out['chunk_error']=max(out['chunk_error'],float((m(x[:,cut:],state=st)-m(x)[:,cut:]).abs().max()))
    assert out['chunk_error']<.002;dump(f'confirm-{seed}-{tag}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        futures=[ex.submit(cal,s) for s in SEEDS]
        write('third-panel.json',33987,json.loads((ROOT/'worlds.json').read_text()),48)
        for f in futures:f.result()
        ds=[json.loads((ROOT/f'cal-{s}.json').read_text()) for s in SEEDS]
        totals={k:np.array([d[k]['freshC'] for d in ds]).sum((0,1)).tolist() for k in ds[0]}
        # Among thresholds preserving fixed grammar, use the strongest protection (largest cutoff).
        # Prioritize all three historical counts, then just target reversals if necessary.
        def rank(k):
            a,b,c=totals[k];return (int(a>=882 and b>=181 and c>=24),int(b>=181),float(k) if b>=181 else b)
        tag='guard:'+max(totals,key=rank);dump('cal-choice.json',dict(best=tag,totals=totals))
        for arm in (tag,'parent','broad'):
            list(ex.map(check,[(s,arm) for s in SEEDS]))
        while not (ROOT/'pair-choice.json').exists():time.sleep(1)
        arm=json.loads((ROOT/'pair-choice.json').read_text())['best'];list(ex.map(check,[(s,arm) for s in SEEDS]))
