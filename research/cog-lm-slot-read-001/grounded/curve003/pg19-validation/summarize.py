"""Aggregate validation on the same books after exclusion under a fixed rule."""
import hashlib, json, math, pathlib
here=pathlib.Path(__file__).resolve().parent
load=lambda n:json.loads((here/n).read_bytes())
panel=load('pg19-validation-panel.json')
audit=load('overlap-audit.json')
previous=here/'overlap-prior-extra.json'
if previous.exists():
    extra=json.loads(previous.read_bytes())
    if extra['panel_sha256']!=audit['panel_sha256']: raise ValueError('audit panel mismatch')
    audit['sources'].update(extra['sources'])
removed={book for s in audit['sources'].values() for book,_ in s['matches']}
title_hints=sorted({b for s in audit['sources'].values() for b in s['title_match_book_ids']})
out=dict(panel_sha256=audit['panel_sha256'],books_before=len(panel),excluded_overlap_books=len(removed),
         remaining=len(panel)-len(removed),title_match_hints=len(title_hints),scanned_sources={k:{
         'sha256':v['sha256'],'records':v['records'],'overlap_pairs':len(v['matches']),
         'matching_documents':len(v['matching_documents'])} for k,v in audit['sources'].items()},models={})
arms=('original','unrelated','local')
for path in [here/'positive-control.json',*sorted(here.glob('*-*-validation.json'))]:
    ref=json.loads(path.read_bytes())
    if ref['panel_sha256']!=audit['panel_sha256']: raise ValueError('score panel mismatch')
    r={(q['book_id'],q['arm']):q for q in ref.get('records',ref.get('per_book')) if q['book_id'] not in removed}
    ids={b['book_id'] for b in panel}-removed
    if set(r)!={(i,a) for i in ids for a in arms}: raise ValueError('incomplete paired results')
    model={'sha256':ref.get('checkpoint_sha256',ref.get('model_sha256')),'exact':{a:sum(r[i,a]['exact'] for i in ids) for a in arms}}
    if 'target_bits' in next(iter(r.values())):
        model['bits_per_target_byte']={a:sum(r[i,a]['target_bits'] for i in ids)/sum(r[i,a]['target_bytes'] for i in ids) for a in arms}
    for a in arms[1:]:
        n=sum(r[i,'original']['exact'] and not r[i,a]['exact'] for i in ids)
        k=sum(not r[i,'original']['exact'] and r[i,a]['exact'] for i in ids)
        model['paired_vs_'+a]={'original_only':n,'control_only':k,'p_one_sided_exact':sum(math.comb(n+k,j) for j in range(n,n+k+1))/2**(n+k)}
    out['models'][path.stem]=model
(here/'SUMMARY.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
