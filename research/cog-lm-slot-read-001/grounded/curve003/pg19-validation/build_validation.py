"""Build native next-word probes using only official PG-19 validation books."""
import hashlib, json, pathlib, re
HERE=pathlib.Path(__file__).resolve().parent
WORD=re.compile(rb"(?<![A-Za-z])[A-Za-z]{4,18}(?![A-Za-z])")
TITLE=re.compile(rb"[A-Z][a-z]{3,17}")
SEAM=768
LOCAL=96
TAG=b'COG-PG19-VALIDATION-v1'
def key(*xs):
    return hashlib.sha256(TAG+b'|'+b'|'.join(str(x).encode() for x in xs)).digest()
def utf8(b):
    try: return b.decode('utf-8')
    except UnicodeDecodeError: return None
def standalone(data, word):
    return re.search(rb'(?<![A-Za-z])'+re.escape(word)+rb'(?![A-Za-z])',data,re.I)
def candidates(raw, ident):
    seen={}
    options=[]
    for m in WORD.finditer(raw):
        w=m[0]
        i=m.start()
        prev=seen.get(w.lower())
        seen[w.lower()]=i
        if prev is None or not TITLE.fullmatch(w) or not 2048<i<len(raw)-2048: continue
        cut=i-1
        if not 105<=cut-prev<=746: continue
        if raw[cut:i]!=b' ' or not re.search(rb'[A-Za-z,][ ]*$',raw[max(0,cut-5):cut]): continue
        full=raw[cut-SEAM:cut]; local=full[-LOCAL:]
        if utf8(full) is None or utf8(local) is None or standalone(local,w): continue
        if not standalone(full[:-LOCAL],w) or not standalone(full[8:-LOCAL],w): continue
        options.append((key(ident,i),cut,full,w,cut-prev))
    return sorted(options)
def build():
    inventory=json.loads((HERE/'validation-manifest.json').read_text())
    books={}
    for row in inventory:
        p=pathlib.PurePosixPath(row['name'])
        if p.parent.name!='validation' or not p.stem.isdigit(): raise ValueError('Not validation')
        source=(HERE/'books'/p.name).read_bytes()
        if hashlib.sha256(source).hexdigest()!=row['sha256']: raise ValueError('Book hash mismatch')
        books[p.stem]=source
    output=[]
    for ident, raw in sorted(books.items(),key=lambda kv:key(kv[0])):
        opts=candidates(raw,ident)
        if not opts: continue
        chosen=None
        for _,cut,full,word,distance in opts:
            for foil_id, foil in sorted(books.items(),key=lambda kv:key(ident,kv[0])):
                if foil_id==ident: continue
                for j in range(16):
                    at=2048+int.from_bytes(key(ident,foil_id,j)[:8],'big')%(len(foil)-6000)
                    distractor=foil[at:at+SEAM-LOCAL]
                    if utf8(distractor) is None or standalone(distractor,word): continue
                    local=full[-LOCAL:]
                    foil_prompt=distractor+local
                    assert len(full)==len(foil_prompt)==SEAM and len(local)==LOCAL
                    assert full[-LOCAL:]==foil_prompt[-LOCAL:]==local
                    assert not standalone(foil_prompt,word)
                    if standalone(foil_prompt,word): continue
                    chosen=dict(book_id=ident,foil_book_id=foil_id,target_byte_offset=cut+1,foil_byte_offset=at,
                                evidence_distance_bytes=distance,target=word.decode(),original=utf8(full),unrelated=utf8(foil_prompt),local=utf8(local))
                    break
                if chosen: break
            if chosen: break
        if chosen: output.append(chosen)
    assert len(output)==len({case['book_id'] for case in output})<=50
    return output
if __name__=='__main__':
    examples=build()
    p=HERE/'pg19-validation-panel.json'
    p.write_text(json.dumps(examples,ensure_ascii=False,indent=2)+'\n')
    print('cases',len(examples),'sha256',hashlib.sha256(p.read_bytes()).hexdigest(),
          'distance range',min(x['evidence_distance_bytes'] for x in examples),max(x['evidence_distance_bytes'] for x in examples))
