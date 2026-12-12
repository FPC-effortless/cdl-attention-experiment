"""Learned bounded archive block retrieval on full real HotpotQA.
Features see only current question and the 32 original resident blocks; no gold support at inference.
Not neural COG; block supervision from annotated sentence spans.
"""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
from sklearn.linear_model import SGDClassifier
from prepare_hotpot import tokens,sha
from hotpot_residency import classify,read

KS=(2,4,8,16)
SEEDS=(17,29,43)
def example(c):
    raw=c["prompt"].encode();cur=(len(raw)-1)//64
    end=max(0,cur-8);start=max(0,end-32)
    ids=list(range(start,end))
    if not ids:return None
    docs=[collections.Counter(tokens(raw[i*64:(i+1)*64].decode("utf8",errors="ignore"))) for i in ids]
    q=set(tokens(c["question"]))
    df=collections.Counter(t for d in docs for t in d)
    avg=sum(sum(d.values()) for d in docs)/len(docs)
    def bm(q,d):
        return sum(math.log(1+(len(docs)-df[t]+.5)/(df[t]+.5))*d[t]*2.2/(d[t]+1.2*(.25+.75*sum(d.values())/max(avg,1))) for t in q if d[t])
    scores=[bm(q,d) for d in docs]
    best=max(range(len(ids)),key=lambda i:scores[i])
    exp=q|set(docs[best])
    feats=[]
    for i,d in enumerate(docs):
        left=docs[i-1] if i else collections.Counter();right=docs[i+1] if i+1<len(docs) else collections.Counter()
        feats.append([scores[i],len(q&set(d)),len(q&set(d))/max(1,len(q)),len(q&set(d))/max(1,len(d)),bm(exp,d),len(set(docs[best])&set(d)),scores[i-1] if i else 0,scores[i+1] if i+1<len(docs) else 0,bm(q,left+d+right),math.log1p(sum(d.values())),(i+1)/len(ids),int(i==best)])
    spans=[(doc,set(range(s//64,(e-1)//64+1))) for doc,_,s,e in c["support_spans"]]
    gold=set().union(*(b for _,b in spans))&set(ids)
    labels=np.array([int(i in gold) for i in ids])
    choices={d:[b for d2,b in spans if d2==d] for d in c["support"]}
    return ids,np.array(feats,dtype=np.float64),labels,gold,choices,end,spans

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    root=Path(a.data);train=root/"train.jsonl";dev=root/"validation.jsonl"
    models={s:SGDClassifier(loss="log_loss",random_state=s,average=True,alpha=.001) for s in SEEDS}
    xs=[];ys=[];seen=positives=blocks=0
    def flush():
        if not xs:return
        X=np.concatenate(xs);Y=np.concatenate(ys)
        for m in models.values():m.partial_fit(X,Y,classes=[0,1])
        xs.clear();ys.clear()
    for c in read(train):
        z=example(c);seen+=1
        if z is None:continue
        ids,x,y,*_=z;xs.append(x);ys.append(y);positives+=int(y.sum());blocks+=len(ids)
        if len(xs)>=256:flush()
    flush()
    counts=collections.defaultdict(collections.Counter)
    for c in read(dev):
        group=classify(c)["fine_stratum"];z=example(c)
        if z is None:
            ids=[];x=np.zeros((0,12));gold=set();choices={d:[set(range(s//64,(e-1)//64+1)) for d2,_,s,e in c["support_spans"] if d2==d] for d in c["support"]};end=max(0,(len(c["prompt"].encode())-1)//64-8)
            spans=[(doc,set(range(s//64,(e-1)//64+1))) for doc,_,s,e in c["support_spans"]]
        else:ids,x,_,gold,choices,end,spans=z
        order={"fifo":list(reversed(range(len(ids)))),"bm25":np.argsort(-x[:,0],kind="stable").tolist()}
        for s,m in models.items():order["learned_"+str(s)]=np.argsort(-m.decision_function(x),kind="stable").tolist() if len(ids) else []
        current=(len(c["prompt"].encode())-1)//64
        local=set(range(end,current+1))
        for method,rank in order.items():
            for k in KS:
                selected={ids[i] for i in rank[:k]};accessible=selected|local
                complete=all(any(b<=accessible for b in ss) for ss in choices.values())
                all_support=all(b<=accessible for _,b in spans)
                for key in ("all",group):
                    v=counts[(method,k,key)];v["n"]+=1;v["one_complete_sentence_per_doc"]+=int(complete);v["all_support"]+=int(all_support)
                    if gold:v["resident_positive_cases"]+=1;v["resident_block_recall_sum"]+=len(gold&selected)/len(gold)
    result={"scope":"trained bounded external block ranker; no COG training; no answer generation; direct annotated original sentence coverage, not semantic accuracy","train_cases":seen,"train_blocks":blocks,"positive_blocks":positives,"train_sha256":sha(train),"validation_sha256":sha(dev),"model_parameter_sha256":{str(s):hashlib.sha256(m.coef_.tobytes()+m.intercept_.tobytes()).hexdigest() for s,m in models.items()},"rows":[]}
    for (m,k,group),v in sorted(counts.items()):
        row={"method":m,"k":k,"stratum":group,**dict(v),"complete_rate":v["one_complete_sentence_per_doc"]/v["n"],"all_support_rate":v["all_support"]/v["n"],"resident_block_recall":v["resident_block_recall_sum"]/v["resident_positive_cases"] if v["resident_positive_cases"] else None}
        result["rows"].append(row)
        if group=="archive_only":print(json.dumps(row),flush=True)
    Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)
if __name__=="__main__":main()
