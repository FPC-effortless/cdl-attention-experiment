from keys028 import *
@torch.inference_mode()
def check(seed):
    m=load(seed,'c11');l=m.parent.core.blocks[0];l.capture_gain=True;data,short,long=cases()
    out={}
    for label,pairs in [('short',short),('long',long)]:
        values=[]
        for j in range(0,len(data),8):
            rows=[];digits=[]
            for i,(w,ns) in enumerate(data[j:j+8],j):
                for src in (0,1):
                    group=make_rows(w,ns,pairs[i],src,'match','far')
                    for q in (0,4):
                        t,y=group[q];rows.append((t,y));digits.append(t.index(':',t.index(pairs[i][src]+':')+len(pairs[i][src])+1)+1)
            s.old.forward(m,rows)
            values.extend(l.logit_trace[torch.arange(len(rows)),digits].sigmoid().square().reshape(-1,2).tolist())
        out[label]=values
    out['scale']=l.conf_scale.exp().item();out['threshold']=l.conf_threshold.tanh().item()
    (ROOT/f'gain-{seed}.json').write_text(json.dumps(out,separators=(',',':')))
    probe((seed,'c11'))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(check,SEEDS))
