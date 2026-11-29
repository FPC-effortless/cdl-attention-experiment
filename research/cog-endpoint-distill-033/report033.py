import numpy as np,json,zipfile,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
seeds=(9731,9743,9769)
def read(path):
    file=root/path
    if not file.exists():file=root/path.replace(':','@')
    return json.loads(file.read_text())
def table(files):
    return {k:np.array([d[k] for d in files]).sum((0,1)).tolist() if k!='chunk_error' else max(d[k] for d in files) for k in files[0]}
def load(tag,stage='test'):return [read(f'{stage}-{s}-{tag}.json') for s in seeds]
def interval(files,ref,k):
    diff=np.array([f[k] for f in files])-np.array([r[k] for r in ref])
    v=diff.sum(0);n=len(v);idx=np.random.default_rng(33997).integers(n,size=(10000,n))
    return dict(delta=v.sum(0).tolist(),interval=np.percentile(v[idx].sum(1),[2.5,97.5],axis=0).T.tolist(),by_seed=diff.sum(1).tolist())
def write():
    r=read('choice.json')['best'];b=read('bchoice.json')['best'];g=read('gchoice.json')['best'];_,ctx,_,t=b.split('_');anch=f'bound_{ctx}_2_{t}'
    tags=list(dict.fromkeys(['parent','broad',r,r.rsplit('-',1)[0]+'-1',r.rsplit('-',1)[0]+'-4',b,anch,g]))
    ds={k:load(k) for k in tags};tot={k:table(v) for k,v in ds.items()};rb=table([read(f'rollback-{s}.json') for s in seeds]);traces={}
    for name in ('Log','Tag','Note','Memo'):
        a=np.array([read(f'trace-{s}.json')[name] for s in seeds])
        traces[name]=[dict(changed=int((a[:,:,i,:,0]>1e-4).sum()),matches_marker=int((a[:,:,i,:,1]>.9999).sum()),matches_rule=int((a[:,:,i,:,2]>.9999).sum()),previously_matches_rule=int((a[:,:,i,:,3]>.9999).sum())) for i in range(2)]
    marks=('Note','Memo','New fact','Item','Desk','Local file')
    res={'results':tot,'rollback':rb,'traces':traces,'stress':{},'paired':{},'passes':{}}
    for tag in tags:
        res['paired'][tag]={k:interval(ds[tag],ds['parent'],k) for k in ds[tag][0] if k!='chunk_error'}
        res['passes'][tag]=tot[tag]['freshC'][1]>=181 and all(tot[tag][f'{i}-{m}'][1]>=115 for i in (0,1) for m in marks)
        if (root/f'stress-{seeds[0]}-{tag}.json').exists():res['stress'][tag]=table(load(tag,'stress'))
    (root/'summary.json').write_text(json.dumps(res,indent=2))
    lines=['# COG-033 endpoint distillation and source-register retention','','Three inherited initialization seeds were evaluated separately. Results pool their counts. Each panel contains 48 world structures; each structure contributes two reversal pairs per seed. The same fitted weights and thresholds are used for all marker conditions within each arm. The two panels exclude enumerated training world identities and owner names. Fresh C is the historical fixed-template benchmark.','','## Acceptance test','','For each arm, require at least 181/288 Fresh C reversals and at least 115/288 for each of six held-out markers on each new panel. Note, Memo and New fact were known failure cases, while Item, Desk and Local file are additional transfer probes. Counts are point estimates. Each slash-separated result below is panel A / panel B, out of 288 on each panel.','','| Arm | Fresh C immediate / reversals / strict | Note | Memo | New fact | Item | Desk | Local file | Pass |','|---|---|---|---|---|---|---|---|---|']
    for k in tags:
        a=tot[k];lines.append('| '+' | '.join([k,' / '.join(map(str,a['freshC'])),*[str(a['0-'+m][1])+' / '+str(a['1-'+m][1]) for m in marks],str(res['passes'][k])])+' |')
    lines+=['','## Register and rollback checks','','At the first Note or Memo marker colon the post-update register had cosine above 0.9999 with that exact word vector in all 576 traces for each marker and changed in all 576. At the corresponding Log and Tag boundaries it changed in zero. The incoming register matched the rule in 560/576. These are repeated traces across three seeds and correlated source/rule conditions. At the second Note colon it already held Note. The traces confirm the content overwritten in this grammar. They cannot identify which syntactic concept the model learned.','','Fresh C rollback of the broad COG-032 repair (immediate / reversal / strict):']
    for k,v in rb.items():lines+=['','- Restore load '+k[0]+', restore sample '+k[-1]+' → '+' / '.join(map(str,v))+'.']
    lines+=['','## Method and limitations','','COG-031 and the broad COG-032 endpoint veto are frozen comparison models. The first search trained 12 configurations per seed: a 24-unit recurrent or local head, direct role labels or selective supervision at assertion boundaries, and original-Log endpoint BCE distillation weights 0, 1, or 4. Log passages and perturbed renderings use the same underlying examples. The word-boundary search fitted four models per seed and screened three thresholds per fit. Two heads use structural features only; two also see frozen first-layer context. Each learned veto receives byte-derived inputs, with explicit rule-load and revision-sample endpoints protected during training. Outputs act only when the incumbent register attempts a load. Stored replay targets are teacher probabilities. The marker labels and endpoint positions are supplied only at training time. The register-aware variant evaluates a cosine threshold at proposed loads; its development search tried five thresholds. Selection used 12 development worlds, first preserving development Log reversal and strict totals, then prioritizing the worst unseen-marker reversal count. All weight, architecture and threshold selections are listed in the choice files. Fixed grammar and held-out test inputs were not used for gradient updates. Featurization and loss families differ between searches; they do not isolate one causal factor across families.','','The readout uses full-vocabulary argmax. Immediate acquisition is out of 1,152, target reversals out of 288 and strict all-16 worlds out of 144 per full panel. The 24-world stress tests halve those denominators. Stress conditions vary rule placement, introductory word, conflicting earlier rule, source length and marker variation. In the masked-rule test the two opposing rule inputs become identical. Perfect paired reversal is impossible. Paired bootstrap intervals in summary.json resample world structures and condition on the fitted seeds. There was no prose benchmark or speed measurement.']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return tags
def pack(tags):
    dest=Path('/mnt/data/COG_033_endpoint_distillation.zip');hs={}
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(root.iterdir()):
            if f.suffix not in ('.pt','.py','.json','.md'):continue
            data=f.read_bytes();name=f.name.replace(':','@');hs[name]=hashlib.sha256(data).hexdigest();z.writestr(name,data)
        z.writestr('SHA256.json',json.dumps(hs,indent=2))
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None and all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in hs.items())
    print(len(hs),dest.stat().st_size)
if __name__=='__main__':pack(write())
