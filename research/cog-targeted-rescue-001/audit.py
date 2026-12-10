"""Audit stored outcomes and the five-byte routing interface, without neural inference."""
import collections, hashlib, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run as experiment
ds=experiment.ds

def main():
    root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
    cor=ds.Corpus(root/'corpus','dev')
    allrows={};summary={};collisions={'write':collections.defaultdict(collections.Counter),'query':collections.defaultdict(collections.Counter)}
    source_archives=[]
    artifacts=json.loads(Path('artifacts.json').read_text())
    for a in artifacts:
        if a['name'].startswith(('downstream-stage3-','downstream-eval-')) and any(a['name'].endswith(f'-{arm}-{seed}') for arm in ('U','U_ctx','A0') for seed in ds.SEEDS):
            p=root/(a['name']+'.zip')
            if not p.exists():p=root/'eval-U-9001.zip'
            assert 'sha256:'+experiment.digest(p)==a['digest']
            source_archives.append({k:a[k] for k in ('id','name','digest','expires_at','size_in_bytes')})
    for arm in ('U','U_ctx','A0'):
        cnt=collections.Counter()
        for seed in ds.SEEDS:
            p=root/f'downstream-eval-{arm}-{seed}'/'qualification.json'
            if not p.exists():p=root/f'eval-{arm}-{seed}'/'qualification.json'
            r=json.loads(p.read_text())
            for panel in r['panels']:
                for row in panel['rows']:
                    k=(seed,row['seed']);allrows.setdefault(k,{})[arm]=row
                    cnt['pairs']+=1;cnt['both_correct']+=row['exact_both'];cnt['different_predictions']+=row['pred'][0]!=row['pred'][1]
                    cnt['correct_endpoints']+=sum(p==y for p,y in zip(row['pred'],row['target']))
                    cnt['query_read_role']+=sum(a[0]==2 for a in row['route'])
                    cnt['query_correct_key']+=sum(a[1]==k for a,k in zip(row['route'],row['target_key']))
                    cnt['query_correct_read_and_key']+=sum(a[0]==2 and a[1]==k for a,k in zip(row['route'],row['target_key']))
                    if arm!='U':continue
                    x,y,lab,q=ds.pair(row['seed'],cor,panel['length'],panel['task'],panel['held'])
                    assert [hashlib.sha256(bytes(a.tolist())).hexdigest() for a in x]==row['sha']
                    for side in range(2):
                        for pos in ((lab[side,:,0]==1)|(lab[side,:,0]==2)).nonzero().flatten().tolist():
                            kind='write' if int(lab[side,pos,0])==1 else 'query'
                            suffix=bytes(x[side,max(0,pos-4):pos+1].tolist()).hex()
                            collisions[kind][f'{seed}:{suffix}'][int(lab[side,pos,1])]+=1
        summary[arm]=dict(cnt)
    assert len(allrows)==2304
    for group in allrows.values():
        assert len(group)==3
        assert len({json.dumps([r['sha'],r['target'],r['target_key']]) for r in group.values()})==1
    alias={}
    for kind,groups in collisions.items():
        n=sum(sum(c.values()) for c in groups.values())
        upper=sum(max(c.values()) for c in groups.values())
        by_seed={}
        for seed in ds.SEEDS:
            selected=[c for key,c in groups.items() if key.startswith(str(seed)+':')]
            total=sum(sum(c.values()) for c in selected);best=sum(max(c.values()) for c in selected)
            by_seed[str(seed)]={'observations':total,'best_possible_correct':best,'accuracy_upper_bound':best/total}
        alias[kind]={'observations':n,'unique_seed_suffix_groups':len(groups),'ambiguous_seed_suffix_groups':sum(len(c)>1 for c in groups.values()),'best_possible_deterministic_key_correct':upper,'empirical_key_accuracy_upper_bound':upper/n,'by_seed':by_seed,'suffixes':{s:dict(c) for s,c in groups.items()}}
    result={'archive_checks':source_archives,'matched_groups':len(allrows),'stored_outcomes':summary,'local_interface_aliasing':alias,'scope':'Empirical deterministic suffix-only address ceiling on this panel, not a bound on full-model accuracy.'}
    (out/'audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('archive_checks','local_interface_aliasing')},indent=2))
    print(json.dumps({k:{a:b for a,b in v.items() if a!='suffixes'} for k,v in alias.items()},indent=2))

if __name__=='__main__':main()
