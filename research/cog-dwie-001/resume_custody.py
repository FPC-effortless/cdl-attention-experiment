"""Resume DWIE source verification with atomic per-article receipts."""
import argparse, collections, concurrent.futures, hashlib, json, subprocess, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage_dwie import go,PIN

def atomic(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=['all','test','train'],default='all')
    p.add_argument('--workers',type=int,default=3,choices=range(1,5))
    a=p.parse_args()
    repo=Path('dwie-upstream')
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
    out=Path('dwie-local');out.mkdir(exist_ok=True)
    receipts=Path('dwie-receipts');receipts.mkdir(exist_ok=True)
    rows=json.loads((repo/'data/article_id_to_url.json').read_text())
    split={r['id']: next(s for s in json.loads((repo/'data/annos'/f"{r['id']}.json").read_text())['tags'] if s in ('test','train')) for r in rows}
    order=sorted(rows,key=lambda r:split[r['id']]!='test')
    assert collections.Counter(split.values())=={'train':702,'test':100}
    def run(r):
        path=receipts/f"{r['id']}.json"
        result=go(r,repo,out)
        atomic(path,result)
        return result
    def save():
        all_results=[]
        for r in rows:
            path=receipts/f"{r['id']}.json"
            if path.exists():all_results.append(json.loads(path.read_text()))
        totals=collections.Counter((split[r['id']],r['status']) for r in all_results)
        s={a:{b:totals[a,b] for aa,b in totals if aa==a} for a in ('test','train')}
        atomic(Path('DWIE_CUSTODY.json'),{'upstream_release':PIN,'total':len(rows),'split_inventory':dict(collections.Counter(split.values())),'counts':s,'results':all_results})
        print(json.dumps(s,sort_keys=True),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for which in (['test','train'] if a.phase=='all' else [a.phase]):
            subset=[r for r in order if split[r['id']]==which]
            for i,_ in enumerate(pool.map(run,subset),1):
                if i%20==0:save()
            save()
if __name__=='__main__': main()
