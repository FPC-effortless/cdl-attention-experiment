"""Audit exact answer-block availability under the actual FIFO cache geometry.
No model weights needed; does not measure recall or semantic information retained in COG state.
"""
import argparse, hashlib, json, re
from pathlib import Path
from collections import Counter
from evaluate_natural_recall import panel,sha
from train import load

def coverage(position,answer_blocks,block=64,recent=8,archive=32):
    # Before scoring query at position p, completed blocks are [0,floor(p/block)).
    # The partial current block is local; the previous recent completed blocks are local.
    current=position//block
    local_start=max(0,current-recent)
    archive_start=max(0,local_start-archive)
    loc={i for i in answer_blocks if local_start<=i<=current}
    arc={i for i in answer_blocks if archive_start<=i<local_start}
    gone={i for i in answer_blocks if i<archive_start}
    if loc|arc|gone!=set(answer_blocks):raise ValueError("future evidence block")
    return {"local":sorted(loc),"archive":sorted(arc),"evicted":sorted(gone)}

def spans(context,answer):
    return [(m.start(),m.end()) for m in re.finditer(re.escape(answer.lower()),context.lower())]

def run(squad,test,examples):
    cases=panel(squad,load(test,8192)[0],examples)
    receipt={"scope":"exact answer-byte block eligibility, not learned retrieval or quality","squad_sha256":sha(squad),"test_sha256":sha(test),"block":64,"recent":8,"archive":32,"examples":examples,"rows":[],"summary":{}}
    for distance in (128,768,1024,1536,2048,2560,4096,8192):
        counts=Counter()
        for qid,title,ctx,q,cs,ix,noise in cases:
            occurrences=spans(ctx,cs[ix])
            if not occurrences:raise ValueError("answer span missing")
            blocksets=[set(range(s//64,(e-1)//64+1)) for s,e in occurrences]
            position=len(ctx)+distance
            # Query start and final prompt byte (the first answer prediction).
            prompt=b"\nQuestion: "+q+b"\nAnswer: "
            points={"question_start":position,"first_answer_prediction":position+len(prompt)-1,"last_answer_prediction":position+len(prompt)+len(cs[ix])-2}
            row={"id":qid,"distance":distance,"answer_occurrence_count":len(occurrences),"positions":{}}
            for name,p in points.items():
                csx=[coverage(p,blocks) for blocks in blocksets]
                result={"complete_local":any(not c["archive"] and not c["evicted"] for c in csx),
                        "complete_archive":any(not c["local"] and not c["evicted"] for c in csx),
                        "complete_accessible":any(not c["evicted"] for c in csx),
                        "any_archive":any(bool(c["archive"]) for c in csx),
                        "all_evicted":all(not c["local"] and not c["archive"] for c in csx)}
                row["positions"][name]=result
                for k,v in result.items():counts[name+"_"+k]+=int(v)
            receipt["rows"].append(row)
        summary={k:int(counts[k]) for k in ("first_answer_prediction_complete_local","first_answer_prediction_complete_archive","first_answer_prediction_complete_accessible","first_answer_prediction_any_archive","first_answer_prediction_all_evicted","last_answer_prediction_complete_accessible")}
        receipt["summary"][str(distance)]=summary
        print(json.dumps({"distance":distance,**summary}),flush=True)
    return receipt

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--squad",required=True);p.add_argument("--test",required=True);p.add_argument("--out",required=True);p.add_argument("--examples",type=int,default=32);a=p.parse_args()
    # Exact block-boundary engineering checks, independent of data.
    assert coverage(576,{0})["archive"]==[0]
    assert coverage(2623,{0})["archive"]==[0]
    assert coverage(2624,{0})["evicted"]==[0]
    assert coverage(575,{0})["local"]==[0]
    receipt=run(a.squad,a.test,a.examples);Path(a.out).write_text(json.dumps(receipt,indent=2))
