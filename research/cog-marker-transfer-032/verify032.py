"""Reload all three repairs and compare streaming versus one-pass inference."""
from candidate032 import *
from marker032 import s,make_rows,change,np
def check():
    out={}
    rec=(np.array([1,3,0,2]),np.array([2,0,2,1]),0,3)
    for f in (load_candidate032,load_selective032,load_assertion032):
        for seed in SEEDS:
            m=f(seed);txt=change(make_rows(rec,['Kim','Van','Ner','Tom'],('Velmart','Selmart'),0,'match','far')[0][0],'Note')
            x=s.old.ids([txt]);errs=[]
            with torch.inference_mode():
                z=m(x)
                for cut in (8,18,42,73):
                    _,carry=m(x[:,:cut],carry=True);errs.append((m(x[:,cut:],state=carry)-z[:,cut:]).abs().max().item())
            assert max(errs)<.002;out[f'{f.__name__}-{seed}']=max(errs)
    (ROOT/'verify.json').write_text(json.dumps(out))
if __name__=='__main__':torch.set_num_threads(1);check()
