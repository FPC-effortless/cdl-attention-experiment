from pathlib import Path
import json,sys
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'cog-directive-scope-035'))
from scope035 import SEEDS,torch,base,s,make_rows,change,read
from checkpoint035 import rebuild
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);ds=read(P.parent/'cog-width-prose-036'/'fresh.json');out={}
    for arch in ('033','035'):
        m=base(seed) if arch=='033' else rebuild(P.parent/'cog-directive-scope-035'/f'COG035-{seed}.pt','selective')
        out[arch]={}
        for marker in ('Log','Desk','Local file','Daily memo','Weather report'):
            rows=[(change(t,marker),y) for w,n,p in ds for src in (0,1) for t,y in make_rows(w,n,p,src,'match','far')]
            counts=Counter();rec=[]
            for i in range(0,len(rows),32):
                batch=rows[i:i+32];pred=m(s.old.ids([t for t,y in batch]))[:,-1].argmax(-1).tolist()
                for (t,y),v in zip(batch,pred):
                    present={ord(c) for c in t.split('What code for ')[0] if c in '0123'}
                    kind='correct' if v==y else 'present_wrong' if v in present else 'absent_digit' if 48<=v<=51 else 'outside_digits'
                    counts[kind]+=1;rec.append((y,v,sorted(present)))
            out[arch][marker]=dict(counts=counts,rows=rec)
    (P/f'byte-{seed}.json').write_text(json.dumps(out))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
