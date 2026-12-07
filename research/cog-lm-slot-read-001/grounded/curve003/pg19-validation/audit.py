"""Check exact normalized 13-word overlaps; no record text in report."""
import argparse, collections, csv, hashlib, json, pathlib, re, unicodedata
parser=argparse.ArgumentParser()
parser.add_argument('--source',action='append',type=pathlib.Path,default=[])
parser.add_argument('--prior',action='append',type=pathlib.Path,default=[])
parser.add_argument('--out',type=pathlib.Path)
a=parser.parse_args()
base=pathlib.Path(__file__).resolve().parent
panel=base/'pg19-validation-panel.json'
rows=json.loads(panel.read_bytes())
def words(s): return tuple(re.findall(r"[^\W_]+(?:['’][^\W_]+)*",unicodedata.normalize('NFKC',s).casefold()))
names={r['book_id'] for r in rows}|{r['foil_book_id'] for r in rows}
with (base/'metadata.csv').open(newline='') as f:
    titles={row[0]:words(row[1]) for row in csv.reader(f) if len(row)>1 and row[0] in names}
if set(titles)!=names: raise ValueError('Incomplete official title catalog for panel')
inverse=collections.defaultdict(set)
for id,title in titles.items(): inverse[title].add(id)
dictgram=collections.defaultdict(dict)
allgrams=set()
for row in rows:
    for arm in ('original','unrelated','local'):
        ws=words(row[arm]+' '+row['target'])
        for i in range(len(ws)-12):
            gram=ws[i:i+13]
            ix=max(range(13),key=lambda j:(len(gram[j]),gram[j]))
            allgrams.add(gram)
            dictgram[gram[ix]].setdefault(ix,collections.defaultdict(set))[gram].add((row['book_id'],arm))
def audit(text, label, result, doc):
    ws=words(text)
    if not ws: return
    first=text.strip().splitlines()[0].strip()
    tt=words(first.strip('= ')) if first.strip().startswith('=') else ()
    if tt in inverse:
        result['title_match_book_ids'].update(inverse[tt])
    for i,w in enumerate(ws):
        for off, grams in dictgram.get(w,{}).items():
            if i>=off and i-off+13<=len(ws):
                hits=grams.get(ws[i-off:i-off+13])
                if hits:
                    result['matches'].update(hits); result['matching_documents'].add(doc)
def iter_strings(value):
    if isinstance(value,str): yield value
    if isinstance(value,list):
        for v in value: yield from iter_strings(v)
    if isinstance(value,dict):
        for v in value.values(): yield from iter_strings(v)
out={'panel_sha256':hashlib.sha256(panel.read_bytes()).hexdigest(),'unique_13_word_grams':len(allgrams),'sources':{}}
for fl in a.source+a.prior:
    label=fl.name
    res={'matches':set(),'matching_documents':set(),'title_match_book_ids':set()}
    if fl in a.source:
        with fl.open() as h:
            n=0
            for line in h:
                if not line.strip(): continue
                z=json.loads(line);n+=1
                audit(z['text'],label,res,n)
    else:
        n=0
        for txt in (fl.read_text().splitlines() if fl.suffix=='.txt' else iter_strings(json.loads(fl.read_bytes()))):
            n+=1
            audit(txt,label,res,n)
    with fl.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    out['sources'][label]={**{k:sorted(v) for k,v in res.items()},'records':n,'sha256':digest}
    print(label,n,'overlaps',len(res['matches']),'title matches',len(res['title_match_book_ids']),flush=True)
(a.out or base/'overlap-audit.json').write_text(json.dumps(out,indent=2)+'\n')
