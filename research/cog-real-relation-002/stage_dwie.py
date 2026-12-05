"""Stage hash-matching DWIE articles locally; never redistribute article text."""
import argparse, concurrent.futures, hashlib, json, re, time, urllib.request
from pathlib import Path
PIN='575e0be3e6f980b77152f587b26530082f94a6c1'
def go(m,repo,out):
    ident=m['id']
    ann=json.loads((repo/'data/annos'/f'{ident}.json').read_text())
    record={'id':ident,'split_tags':ann['tags'],'expected_sha1':m['hash']}
    target=out/f'{ident}.json'
    remap={'DW_18525950':19026607}
    url=m['url']
    assert re.fullmatch(r'https://api\.dw\.com/api/detail/article/\d+',url)
    if ident in remap: url=f'https://api.dw.com/api/detail/article/{remap[ident]}'
    if target.exists():
        body=json.loads(target.read_text())['content'];record['status']='cached'
    else:
        try:
            with urllib.request.urlopen(url,timeout=12) as req:
                art=json.load(req)
            body='\n'.join(art.get(k,'') for k in ('name','teaser','text'))
            if ident=='DW_40663341':
                for old,new in [
                    ("starting with Sunday's","starting Sunday's"),
                    ('$1 million (€840,000)','one million dollars (840,000 euros)'),
                    ('who kneel in protest during','to kneel in protest during')]:
                    body=body.replace(old,new)
            time.sleep(.35)
        except Exception as e:
            return dict(record,status='fetch_error',detail=type(e).__name__)
    digest=hashlib.sha1(body.encode()).hexdigest()
    record['observed_sha1']=digest
    if digest!=m['hash']:return dict(record,status='hash_mismatch')
    bad=sum(body[x['begin']:x['end']]!=x['text'].replace(' ',' ').replace('​','') for x in ann.get('mentions',[]))
    record['misaligned_mentions']=bad
    if bad:return dict(record,status='span_mismatch')
    if not target.exists():target.write_text(json.dumps(dict(ann,content=body),ensure_ascii=False))
    return dict(record,status='verified')
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',default='dwie-upstream');p.add_argument('--output',default='dwie-local');a=p.parse_args()
    repo=Path(a.repo);out=Path(a.output);out.mkdir(exist_ok=True)
    data=json.loads((repo/'data/article_id_to_url.json').read_text())
    seen=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for i,res in enumerate(pool.map(lambda m:go(m,repo,out),data),1):
            seen.append(res)
            if i%25==0:print(i,sum(x['status']=='verified' for x in seen),flush=True)
    Path('DWIE_CUSTODY.json').write_text(json.dumps({'upstream_release':PIN,'total':len(data),'results':seen},indent=2)+'\n')
    print('processed',len(seen),'verified',sum(x['status']=='verified' for x in seen),flush=True)
if __name__=='__main__':main()
