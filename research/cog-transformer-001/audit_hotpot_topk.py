"""Exact support-sentence coverage vs archive budget, no model claims."""
import argparse,collections,json
from pathlib import Path
from hotpot_residency import classify,read
from prepare_hotpot import sha

def analyze(case,block=64,recent=8,archive=32):
    p=len(case["prompt"].encode())-1
    cur=p//block
    local=max(0,cur-recent)
    oldest=max(0,local-archive)
    sentence_blocks=[]
    for doc,sid,s,e in case["support_spans"]:
        blocks=set(range(s//block,(e-1)//block+1))
        sentence_blocks.append((doc,sid,blocks))
    by_doc={d:[b for d2,_,b in sentence_blocks if d2==d] for d in case["support"]}
    all_blocks=set().union(*(b for _,_,b in sentence_blocks))
    remote={b for b in all_blocks if oldest<=b<local}
    missing={b for b in all_blocks if b<oldest}
    # Minimum simultaneous remote selections for one complete annotated sentence per doc.
    # Exact union minimization over each document's reachable sentence choices.
    import itertools
    choices=[[{b for b in blocks if b<local} for blocks in ss if all(b>=oldest for b in blocks)] for ss in by_doc.values()]
    min_doc=min((len(set().union(*x)) for x in itertools.product(*choices)),default=None) if all(choices) else None
    return {"fine_stratum":classify(case)["fine_stratum"],"all_support_remote_blocks":len(remote),"evicted_support_blocks":len(missing),"min_remote_blocks_one_sentence_per_doc":min_doc}
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    src=Path(a.data)/"validation.jsonl"
    stats=collections.defaultdict(collections.Counter);hist=collections.defaultdict(collections.Counter)
    for r in read(src):
        x=analyze(r)
        for group in ("all",x["fine_stratum"]):
            c=stats[group];c["n"]+=1
            n=x["min_remote_blocks_one_sentence_per_doc"]
            hist[group]["unreachable" if n is None else str(n)]+=1
            for k in (2,4,8,16):
                c[f"all_sentences_fit_k{k}"]+=int(x["evicted_support_blocks"]==0 and x["all_support_remote_blocks"]<=k)
                c[f"one_sentence_per_doc_fits_k{k}"]+=int(n is not None and n<=k)
    receipt={"scope":"exact simultaneous original sentence-block coverage at final prompt position; not semantic necessity, learned recall or a model accuracy upper bound","validation_sha256":sha(src),"counts":{k:dict(v) for k,v in stats.items()},"minimum_k_histogram":{k:dict(v) for k,v in hist.items()}}
    Path(a.out).write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
if __name__=="__main__":main()
