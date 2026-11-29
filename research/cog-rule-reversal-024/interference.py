"""Isolate damage after the proposed revision on the revised person alone."""
from study import *
import time
@torch.inference_mode()
def run(job):
    seed,pos,obj=job
    tag=f'{seed}-match-{pos}-single-{obj}'
    p=ROOT/(tag+'.pt')
    while not (ROOT/('second-'+tag+'.json')).exists():time.sleep(2)
    m=restore(seed,'owner','ctx-{}-owner-2')
    m.load_state_dict(torch.load(p,weights_only=True));m.eval()
    records=seal_panel();out={}
    for mode in ('facts','spaces','none'):
        flags=[];gaps=[]
        for j in range(0,len(records),12):
            rows=[];old=[];new=[]
            for w,ns in records[j:j+12]:
                for src in (0,1):
                    group=make_rows(w,ns,PAIRS[0],src,'match',pos)
                    for q in (0,4):
                        text,y=group[q]
                        start=text.index('Log: ',text.index(PAIRS[0][src]+':'))
                        end=text.index('What code')
                        if mode!='facts':
                            repl=' '*(end-start) if mode=='spaces' else ''
                            text=text[:start]+repl+text[end:]
                        rows.append((text,y))
                        old.append(48+int(w[1][w[2]]));new.append(48+w[3])
            z,y=s.old.forward(m,rows);ii=torch.arange(len(y))
            flags.extend((z.argmax(1)==y).reshape(-1,2,2).int().tolist())
            gaps.extend((z[ii,new]-z[ii,old]).reshape(-1,2,2).tolist())
        out[mode]={'correct':flags,'new_minus_old':gaps}
    (ROOT/('load-'+tag+'.json')).write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,itertools.product(SEEDS,('far','near'),('standard','margin'))))
