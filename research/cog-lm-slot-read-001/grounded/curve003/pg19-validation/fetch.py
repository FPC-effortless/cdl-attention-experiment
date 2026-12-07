import base64, concurrent.futures, hashlib, json, pathlib, re, urllib.parse, urllib.request
def get(row):
    name=row['name']
    if not re.fullmatch(r'validation/[0-9]+\.txt',name): raise ValueError(name)
    url='https://storage.googleapis.com/deepmind-gutenberg/'+urllib.parse.quote(name)+'?generation='+row['generation']
    with urllib.request.urlopen(url,timeout=25) as f: raw=f.read()
    if len(raw)!=int(row['size']) or base64.b64encode(hashlib.md5(raw).digest()).decode()!=row['md5Hash']: raise ValueError(name+' integrity')
    (pathlib.Path('books')/pathlib.Path(name).name).write_bytes(raw)
    return dict(row,sha256=hashlib.sha256(raw).hexdigest())
p=pathlib.Path('books'); p.mkdir(exist_ok=True)
idx=json.loads(pathlib.Path('validation-index.json').read_text())
if idx.get('nextPageToken') or len(idx['items'])!=50: raise ValueError('Incomplete official validation inventory')
with concurrent.futures.ThreadPoolExecutor(8) as pool: out=list(pool.map(get,idx['items']))
pathlib.Path('validation-manifest.json').write_text(json.dumps(out,indent=2)+'\n')
print(len(out),sum(int(r['size']) for r in out))
