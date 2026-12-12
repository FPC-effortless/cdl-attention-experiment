"""Train a non-neural evidence ranker on real HotpotQA training rows.
This is an external retrieval baseline, NOT a COG or end-to-end QA result.
"""
import argparse,collections,json,math
from pathlib import Path
import numpy as np
from sklearn.linear_model import SGDClassifier
from prepare_hotpot import tokens,sha
from hotpot_residency import classify

def read(path):
    with open(path) as f:
        for line in f:yield json.loads(line)
def features(case):
    q=set(tokens(case["question"]))
    title=[set(tokens(s)) for s in case["titles"]]
    docs=[collections.Counter(tokens(s)) for s in case["docs"]]
    df=collections.Counter(t for d in docs for t in d)
    avg=sum(sum(d.values()) for d in docs)/len(docs)
    def bm25(q,d):
        size=sum(d.values())
        return sum(math.log(1+(len(docs)-df[t]+.5)/(df[t]+.5))*d[t]*2.2/(d[t]+1.2*(.25+.75*size/max(avg,1))) for t in q if d[t])
    lexical=[bm25(q,d) for d in docs]
    best=max(range(len(docs)),key=lambda i:lexical[i])
    expanded=set(title[best])|q
    return np.array([[lexical[i],len(q&t),len(q&t)/max(1,len(t)),len(q&set(d))/max(1,len(q)),bm25(expanded,d),len(title[best]&set(d)),len(t&set(docs[best])),int(i==best),math.log1p(sum(d.values()))] for i,(t,d) in enumerate(zip(title,docs))],dtype=np.float64)
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    root=Path(a.data);train=root/"train.jsonl";dev=root/"validation.jsonl"
    model=SGDClassifier(loss="log_loss",random_state=17,average=True,alpha=.001)
    xs=[];ys=[];seen=0;positive=0
    for case in read(train):
        feat=features(case);labels=[int(i in case["support"]) for i in range(len(feat))]
        xs.append(feat);ys.extend(labels);seen+=1;positive+=sum(labels)
        if len(xs)==256:
            model.partial_fit(np.concatenate(xs),ys,classes=[0,1]);xs=[];ys=[]
    if xs:model.partial_fit(np.concatenate(xs),ys,classes=[0,1])
    counts=collections.defaultdict(collections.Counter)
    for case in read(dev):
        x=features(case);gold=set(case["support"])
        for method,scores in (("bm25",x[:,0]),("trained_ranker",model.decision_function(x))):
            predicted=set(np.argsort(-scores,kind="stable")[:2].tolist())
            for stratum in ["all",case["type"],classify(case)["fine_stratum"],"beyond_2624" if any(len(case["prompt"].encode())-e>2624 for _,_,s,e in case["support_spans"]) else "within_2624"]:
                c=counts[method+"_"+stratum];c["n"]+=1;c["exact_pair"]+=int(predicted==gold);c["complete_support"]+=int(gold<=predicted);c["support_recall_sum"]+=len(predicted&gold)/len(gold)
    result={"scope":"trained external passage ranker only; no answer generation or COG training","train_cases":seen,"positive_doc_labels":positive,"train_sha256":sha(train),"validation_sha256":sha(dev),"metrics":{k:dict(v)|{"exact_pair_rate":v["exact_pair"]/v["n"],"mean_support_recall":v["support_recall_sum"]/v["n"]} for k,v in counts.items()}}
    Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=="__main__":main()
