"""Can a trained alias supply the source signal for a successful withheld pairing?"""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from recombine import data,format_episode,parity,ids,build_model

def swap_first_bg(receiver,donor):
    h,b=receiver[0][0]
    bank=torch.cat((b[:,:8],donor[0][0][1][:,8:]),1)
    return [(h,bank),*receiver[0][1:]],*receiver[1:]

@torch.inference_mode()
def test(m,d,worlds,rescue=False):
    rows=[];fold=int(d["fold"]=="odd")
    for w,pred in zip(worlds,np.array(d["fresh_facts"]).reshape(-1,4,4)):
        seen=[f for f in range(4) if parity(w,f)==fold]
        for f in range(4):
            if f in seen:continue
            row=format_episode(w,f)
            correct=pred[f].tolist()==[v-48 for _,v in row]
            if correct != rescue:
                for donor in seen:
                    if not rescue or pred[donor].tolist()==[v-48 for _,v in format_episode(w,donor)]:
                        rows.append((w,f,donor))
    results={}
    for i in range(0,len(rows),12):
        group=rows[i:i+12];variants={}
        for label,j in (("receiver",1),("donor",2)):
            for role in (0,1):
                cells=[format_episode(t[0],t[j])[2*role][0].split(" What code")[0]+" " for t in group]
                # Immediately after the source word, the rest of both histories is identical.
                prefix=[s.rsplit(". ",2)[0]+". " for s in cells]
                cut=len(prefix[0])+4
                x=ids(cells)
                _,st,_=m(x[:,:cut],features=True)
                variants[label,role]=(x[:,cut:],st)
        qs=[ids(["What code"+format_episode(w,f)[q][0].split("What code")[1] for w,f,_ in group]) for q in (0,1)]
        truth=np.array([[y-48 for _,y in format_episode(w,f)] for w,f,_ in group])
        for label,source,flip in (("native","receiver",False),("same_alias_opposite","receiver",True),
                                  ("other_alias_same","donor",False),("other_alias_opposite","donor",True)):
            pred=[]
            for role in (0,1):
                tail,st=variants["receiver",role]
                st=swap_first_bg(st,variants[source,role^int(flip)][1])
                _,st,_=m(tail,state=st,features=True)
                pred.extend(m(q,state=st,features=True)[0][:,-1].argmax(-1).numpy()-48 for q in qs)
            y=truth[:,[2,3,0,1]] if flip else truth
            result=(np.stack(pred,axis=1)==y).all(1)
            results.setdefault(label,[]).extend(result.astype(int).tolist())
    assert sum(results.get("native",[]))==(0 if rescue else len(rows))
    return dict(eligible_donors=len(rows),unique_recipient_episodes=len({(tuple(w),f) for w,f,_ in rows}),counts={k:sum(v) for k,v in results.items()},
                unique_recipient_successes={k:len({(tuple(w),f) for (w,f,_),ok in zip(rows,v) if ok}) for k,v in results.items()})

if __name__=="__main__":
    torch.set_num_threads(1);root=Path(sys.argv[1]);out={}
    for seed in (9731,9743,9769):
        for fold in ("even","odd"):
            label=f"C-{seed}-{fold}";d=json.loads((root/"results"/(label+".json")).read_text())
            model=build_model("C",seed);model.load_state_dict(torch.load(root/"weights"/(label+".pt"),weights_only=True));model.eval()
            out[label]={phase:test(model,d,data(seed)[1],rescue) for phase,rescue in (("success",False),("rescue",True))}
    (root/"signal.json").write_text(json.dumps(out,indent=2))
