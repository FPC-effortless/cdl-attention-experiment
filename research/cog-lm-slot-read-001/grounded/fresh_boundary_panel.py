"""Lock a new natural final-word panel from unused LAMBADA development passages."""
import argparse, collections, hashlib, json, re, zipfile
from pathlib import Path

LAMBADA='f5b0f1e38fcdad6a1cd3a17bee4b6932a28cd9c5f463ada970c61de0f8679f2f'
TRAIN='3347bf23ce03e788044f237434fc41af369734532c64a8cc9186a2d62681c273'
PANEL_RX=re.compile(r"(?<=\s)([A-Za-z]{4,24})[\s.!?,;:\"'”“’…]*\Z")
TERMS=re.compile(r'[a-z0-9]+')
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def words(x):return TERMS.findall(x.lower())
def gram13(text):
    ws=words(text);return {' '.join(ws[i:i+13]) for i in range(len(ws)-12)}
def build(src,prior,train):
    assert sha(src)==LAMBADA and sha(train)==TRAIN
    with zipfile.ZipFile(prior) as z:rec=json.loads(z.read('RESULTS.json'))
    previous=[v['id'] for v in rec['rows']['native']]
    assert len(previous)==len(set(previous))==256 and digest(''.join(previous).encode())==rec['panel']['indices_sha256']
    all_text={digest(x.encode()):x for x in (l.strip() for l in src.read_text().splitlines()) if x}
    assert set(previous)<=all_text.keys()
    old_grams=set.union(*(gram13(all_text[h]) for h in previous))
    pool={}
    for h,t in sorted(all_text.items()):
        if h in previous:continue
        match=PANEL_RX.search(t)
        if not match:continue
        raw=t[:match.start(1)].encode();target=match[1].encode()
        if not 160<=len(raw)<=512 or not raw.endswith(b' ') or raw[-96]&192==128:continue
        same=rb'(?<![A-Za-z])'+re.escape(target)+rb'(?![A-Za-z])'
        if not re.search(same,raw[:-96],re.I) or re.search(re.escape(target),raw[-96:],re.I):continue
        grams=gram13(t)
        if not grams or old_grams&grams:continue
        # Keep foils and other selected passages from duplicate excerpts.
        pool[h]=(raw,target,grams)
    at={}
    for h,(_,_,gg) in pool.items():
        for g in gg:at.setdefault(g.partition(' ')[0],{}).setdefault(g,set()).add(h)
    overlaps=set()
    with train.open(encoding='utf8') as f:
        for line in f:
            ws=words(json.loads(line)['text'])
            for j,w in enumerate(ws[:-12]):
                known=at.get(w)
                if known:overlaps.update(known.get(' '.join(ws[j:j+13]),()))
    rows=[];used=set()
    for h,(raw,target,grams) in pool.items():
        if h in overlaps or grams&used:continue
        k=len(raw)-96
        q=next((p[:k] for oid,text in sorted(all_text.items(),key=lambda x:digest((h+x[0]).encode())) if oid!=h and oid not in previous and len(p:=text.encode())>=k and (len(p)==k or p[k]&192!=128) and target.lower() not in p[:k].lower() and not grams&gram13(p[:k].decode())),None)
        if q is None:continue
        aligned={'full':raw[:-1].decode(),'foil':(q+raw[-96:-1]).decode(),'local':raw[-96:-1].decode()}
        assert aligned['full'].encode()[-95:]==aligned['foil'].encode()[-95:]==aligned['local'].encode() and len(aligned['full'].encode())==len(aligned['foil'].encode())
        rows.append(dict(id=h,target=' '+target.decode(),prompts=aligned))
        used.update(grams)
        if len(rows)==256:break
    assert len(rows)>=100,len(rows)
    meta=dict(name='COG-LM-FRESH-BOUNDARY-001',corpus=LAMBADA,train=TRAIN,prior=rec['panel']['indices_sha256'],candidate_passages=len(pool),overlap_rejected=len(overlaps),n=len(rows),panel_sha256=digest(json.dumps(rows,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()),ordered_ids_sha256=digest(''.join(r['id'] for r in rows).encode()))
    return meta,rows
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('src','prior','train','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();meta,rows=build(a.src,a.prior,a.train)
    a.out.write_text(json.dumps(dict(meta=meta,rows=rows),ensure_ascii=False))
    print(json.dumps(meta))
