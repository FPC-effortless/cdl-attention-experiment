"""Verify the DFKI text mirror against each original DWIE hash and annotation."""
import argparse, collections, hashlib, json, subprocess, sys
from pathlib import Path
import pyarrow.parquet as pq
PIN='575e0be3e6f980b77152f587b26530082f94a6c1'
MIRROR='4c7962803a9764b8ea5672dfcfbf3b0d62a77877'
def main():
    a=argparse.ArgumentParser();a.add_argument('parquet',type=Path);a.add_argument('--output',default='dwie-mirror-local',type=Path);a.add_argument('--receipt',default='DWIE_MIRROR_CUSTODY.json',type=Path);q=a.parse_args()
    repo=Path('dwie-upstream')
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
    q.output.mkdir(exist_ok=True)
    rows=pq.read_table(q.parquet,columns=['id','content']).to_pylist()
    index={r['id']:r['content'] for r in rows}
    assert len(index)==len(rows)
    manifest=json.loads((repo/'data/article_id_to_url.json').read_text())
    out=[]
    for r in manifest:
        ident=r['id'];ann=json.loads((repo/'data/annos'/f'{ident}.json').read_text())
        report={'id':ident,'split_tags':ann['tags'],'expected_sha1':r['hash']}
        body=index.get(ident)
        alt=Path('dwie-local')/f'{ident}.json'
        for route, get in [('DFKI',lambda: body),('direct-recovered',lambda: json.loads(alt.read_text())['content'] if alt.exists() else None)]:
            t=get()
            if t is None:
                if route=='DFKI':report['status']='missing'
                continue
            digest=hashlib.sha1(t.encode()).hexdigest()
            bad=sum(t[x['begin']:x['end']]!=x['text'].replace(' ',' ').replace('​','') for x in ann.get('mentions',[]))
            if digest!=r['hash']:
                if route=='DFKI':report.update(status='hash_mismatch',observed_sha1=digest)
                continue
            if bad:
                if route=='DFKI':report.update(status='span_mismatch',misaligned_mentions=bad)
                continue
            report.update(status='verified',observed_sha1=digest,misaligned_mentions=0,source=route)
            (q.output/f'{ident}.json').write_text(json.dumps(dict(ann,content=t),ensure_ascii=False))
            break
        out.append(report)
    totals=collections.Counter((r['split_tags'][-1],r['status']) for r in out)
    counts={a:{b:totals[a,b] for aa,b in totals if aa==a} for a in ('test','train')}
    report=dict(upstream_release=PIN,mirror_commit=MIRROR,parquet_sha256=hashlib.sha256(q.parquet.read_bytes()).hexdigest(),manifest_total=len(manifest),mirror_total=len(rows),counts=counts,results=out)
    q.receipt.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(counts))
if __name__=='__main__':main()
