import collections, hashlib, json
from pathlib import Path
from train import ROOT,read
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    clean,original=read()
    result={}
    for i,part in enumerate(('train','dev','test')):
        p=ROOT/f're2docred_{part}_re.json'
        data=clean[i]
        gold=collections.Counter()
        invalid=0
        for d in data:
            z={(l['h'],l['t'],l['r']) for l in d['labels']}
            gold.update(raw=len(d['labels']),unique=len(z))
            for cluster in d['vertexSet']:
                for m in cluster:
                    a,b=m['pos'];invalid+=not(0<=m['sent_id']<len(d['sents']) and 0<=a<b<=len(d['sents'][m['sent_id']]))
            ids=[set(m['sent_id'] for m in ms) for ms in d['vertexSet']]
            gold['noncooccurring']+=sum(not(ids[a]&ids[b]) for a,b,_ in z)
        result[part]=dict(upstream_documents=original[i],used_documents=len(data),labels=dict(gold),invalid_mention_spans=invalid,sha256=digest(p))
    Path('AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
