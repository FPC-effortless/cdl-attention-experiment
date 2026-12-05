from run import *

def clark(tk,p,pick):
    hist=C.defaultdict(list)
    for r in csv.DictReader((p/'questions.csv').open()):hist[r['Question']].append(r)
    by=C.defaultdict(list)
    for r in csv.DictReader((p/'property_to_results.csv').open()):
        if r['selected_link'] and r['subjectLabel'] and r['objectLabel']:by[r['propertyLabel'],r['objectLabel'].strip().casefold()].append(r)
    docs=[]; seen=set()
    raw=json.loads((p/'external_sources.json').read_text())
    for t,l,r in sorted((t,l,r) for l,rr in raw.items() for t,r in rr.items()):
        ar=r['archive_url']; s=r['source_text']
        if not ar or ar in seen or not s.strip() or (r['source_timestamp'] and r['source_timestamp'][:10]>t[:10]):continue
        seen.add(ar); c=C.Counter(tokens(s));docs.append((t,l,c,sum(c.values()),s))
    instances=[]; previous={}; windows_by={}; ps=[]
    for t,qs in sorted(json.loads((p/'timestamp_to_questions.json').read_text()).items()):
        elig=[i for i,d in enumerate(docs) if d[0]<=t];df=C.Counter(); urls=C.defaultdict(list)
        for i in elig:df.update(docs[i][2].keys());urls[url(docs[i][1])].append(i)
        avg=statistics.mean(docs[i][3] for i in elig)
        today=D.date.fromisoformat(t[:10])
        fresh={i:2**(-(today-D.date.fromisoformat(docs[i][0][:10])).days/365.25) for i in elig}
        for q in sorted(set(qs)):
            valid=[r for r in hist[q] if (not r['Known start timestamp'] or r['Known start timestamp']<=t) and (not r['Known end timestamp'] or t<r['Known end timestamp']) and r['Answer'].strip()]
            aset={r['Answer'].strip().casefold() for r in valid}
            if len(aset)!=1 or next(iter(aset)) in ('yes','no','none'):continue
            a=next(iter(aset)); prev=previous.get(q)
            previous[q]=(a,None)
            qt=set(tokens(q))
            def score(i):
                c=docs[i][2];dv=.25+.75*docs[i][3]/avg
                return sum(math.log1p((len(elig)-df[w]+.5)/(df[w]+.5))*2.2*c[w]/(c[w]+1.2*dv) for w in qt if c[w])+2*fresh[i]
            order=sorted(elig,key=lambda i:(score(i),docs[i][0],-i),reverse=True)[:1]
            # Candidate windows are fixed before consulting gold URLs/answers.
            ix=[]
            for i in order:
                key=(q,i,t) if pick else (q,i)
                if key not in windows_by:
                    if pick:
                        passage=pick(tk,q,docs[i][4],df,len(elig))
                    else:
                        d=docs[i][4]; w=bestwindows(tk,q,d)
                        passage=d[w[0][-1][0][0]:w[0][-1][-1][1]] if w else ''
                    windows_by[key]=len(ps) if passage else None
                    if passage:ps.append((q,passage,i))
                ix.append(windows_by[key])
            label_links={url(r['selected_link']) for v in valid for r in by[v['Question type'],a] if ' '+' '.join(tokens(r['subjectLabel']))+' ' in ' '+' '.join(tokens(q))+' ' and (not r['startDate'] or r['startDate']==v['Start timestamp'])}
            gold={i for l in label_links for i in urls[l]}
            if not gold:continue
            mode='first' if prev is None else ('stable' if prev[0]==a else 'changed')
            previous[q]=(a,len(instances))
            instances.append(dict(q=digest(q),cut=t,answer=norm(a),before=prev[1] if prev else None,kind=mode,indices=ix,rank1=order[0] in gold,rank5=order[0] in gold,article=order[0],literal=any(' '+norm(a)+' ' in ' '+norm(ps[j][1])+' ' for j in ix if j is not None)))
    return ps,instances
