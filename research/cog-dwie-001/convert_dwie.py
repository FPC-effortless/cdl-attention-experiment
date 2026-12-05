"""Deterministic raw-token conversion for preregistered DWIE validation."""
import argparse, bisect, collections, hashlib, json, re
from pathlib import Path

def mapped(tags):
    ts=set(tags)
    for tag,typ in [('person','PER'),('organization','ORG'),('location','LOC'),('gpe','LOC'),
                    ('time','TIME'),('money','NUM'),('quantity','NUM'),('number','NUM')]:
        if 'type::'+tag in ts:return typ
    return 'MISC'

def tokenize(txt):
    ss=[]; current=[]; spans={};previous=0
    for m in re.finditer(r"\w+|[^\w\s]",txt,re.UNICODE):
        if current and '\n' in txt[previous:m.start()]:
            ss.append(current); current=[]
        spans[m.start(),m.end()]=(len(ss),len(current))
        current.append(m.group());previous=m.end()
        if m.group() in '.!?':
            ss.append(current);current=[]
    if current:ss.append(current)
    return ss,spans

def convert(row):
    text=row['content']; sents,offsets=tokenize(text)
    a={l:(s,i) for (l,r),(s,i) in offsets.items()}
    b={r:(s,i+1) for (l,r),(s,i) in offsets.items()}
    entities=row['concepts']
    idx={v['concept']:i for i,v in enumerate(entities)}
    cluster=[[] for _ in entities]
    begins=[l for l,r in offsets]
    annotation_sentences=[set() for _ in entities]
    missed=0
    for match in row.get('mentions',[]):
        pos=bisect.bisect_right(begins,match['begin'])-1
        if pos>=0 and match['concept'] in idx:
            annotation_sentences[idx[match['concept']]].add(a[begins[pos]][0])
        start=a.get(match['begin']);end=b.get(match['end'])
        if start is None or end is None or start[0]!=end[0] or start[1]>=end[1] or match['concept'] not in idx:
            missed+=1;continue
        s,l=start;_,r=end
        k=idx[match['concept']]
        cluster[k].append(dict(sent_id=s,pos=[l,r],type=mapped(entities[k].get('tags',[]))))
    bad_relation=sum(x['s'] not in idx or x['o'] not in idx for x in row['relations'])
    assert not bad_relation,(row['id'],bad_relation)
    labels=[dict(h=idx[q['s']],t=idx[q['o']],r=q['p'],evidence=[]) for q in row['relations']]
    return dict(title=row['id'],sents=sents,vertexSet=cluster,labels=labels,annotation_sentences=[sorted(s) for s in annotation_sentences]),missed

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',default='dwie-local');p.add_argument('--out',required=True);p.add_argument('--custody',default='DWIE_CUSTODY.json');a=p.parse_args()
    custody=json.loads(Path(a.custody).read_text())['results']
    acceptable={r['id'] for r in custody if r['status']=='verified'}
    train_ids=sorted([r['id'] for r in custody if 'train' in r['split_tags'] and r['id'] in acceptable],
                     key=lambda u:hashlib.sha256(u.encode()).hexdigest())
    official={r['id'] for r in custody if 'test' in r['split_tags']}
    if len(train_ids)<688 or len(official)!=100 or not official<=acceptable:
        raise SystemExit(f'Coverage gate: {len(train_ids)}/702 train, {len(official&acceptable)}/100 test; missing test: {sorted(official-acceptable)}')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    summary={}
    for part,ids in [('train',train_ids[88:]),('dev',train_ids[:88]),('test',sorted(official))]:
        ds=[];bad=total=0
        for ident in ids:
            doc=json.loads((Path(a.source)/f'{ident}.json').read_text());v,m=convert(doc)
            ds.append(v);bad+=m;total+=len(doc.get('mentions',[]))
        f=out/f're2docred_{part}_re.json'
        f.write_text(json.dumps(ds,ensure_ascii=False))
        summary[part]=dict(documents=len(ds),mentions=total,unaligned=bad,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    (out/'CONVERSION_AUDIT.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))
if __name__=='__main__':main()
