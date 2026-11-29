from pathlib import Path
import json,zipfile,hashlib
import numpy as np
P=Path(__file__).resolve().parent
def get(f):return json.loads((P/f).read_text())
def load(k):return [get(f'{k}-{s}.json') for s in (9731,9743,9769)]
def merged(ds):
    if isinstance(ds[0],dict):return {k:merged([d[k] for d in ds]) for k in ds[0]}
    return np.asarray(ds).sum((0,1)).tolist()
def fmt(v):return ' / '.join(map(str,v))
def table(data):
    cols=list(next(iter(data.values())));return ['| Condition | '+' | '.join(cols)+' |','|---'*(len(cols)+1)+'|']+['| '+key.replace('|',' · ')+' | '+' | '.join(fmt(row[c]) for c in cols)+' |' for key,row in data.items()]
def run():
    stages=('screen','confirm','oracle','post','graft','learned','collision','select-test')
    sums={k:merged(load(k)) for k in stages};m=sums['confirm'];v=sums['learned'];ws=load('whitespace');sums['space']={k:[d[k] for d in ws] for k in ws[0]}
    scores=get('scores.json');parts=load('overlap');over={}
    for k in parts[0]:
        metrics=[]
        for d in parts:
            z=np.array(d[k]);pos=z[:,1];neg=z[:,[0,2,3]].ravel();g=pos[:,None]-neg;metrics.append(float((np.mean(g>0)+.5*np.mean(g==0))))
        over[k]=metrics
    sums['overlap_auroc']=over
    diff={}
    for k in v:
        parent=np.array([d[k]['none/native'] for d in load('confirm')])
        alt=np.array([d[k]['learned'] for d in load('learned')]);delta=alt-parent
        z=delta.sum(0);ix=np.random.default_rng(35031).integers(len(z),size=(10000,len(z)))
        diff[k]={'delta':z.sum(0).tolist(),'seed_deltas':delta.sum(1).tolist(),'conditional_95':np.percentile(z[ix].sum(1),[2.5,97.5],axis=0).T.tolist()}
    sums['paired']=diff
    (P/'summary.json').write_text(json.dumps(sums,indent=2))
    lines=['# COG-035 directive scope and ordinary fact writes','','All primary counts are immediate later-owner acquisition / target reversals / all 16 answers. For 48 worlds and 3 fitted seeds the respective denominators are 1,152 / 288 / 144. Stress tests with 16 worlds use 384 / 96 / 48. The source-collision tests with 24 worlds use 576 / 144 / 72.','',
    '## Frozen-model confirmation','','The trained controller sees only raw bytes. The exact-owner diagnostic uses an explicit roster of previously written owners. The key proxy compares candidate write keys at digit positions supplied by the byte format.','']
    rows={k:{'COG-033':m[k]['none/native'],'Broad COG-032':v[k]['broad'],'COG-034 gain':v[k]['gain034'],'Learned COG-035':v[k]['learned'],'Cue plus exact-owner floor':m[k]['cue/floor']} for k in v}
    for k in sums['select-test']:
        rows[k]['Selective COG-035']=next(iter(sums['select-test'][k].values()))
    for row in rows.values():row.setdefault('Selective COG-035',['—'])
    lines+=table(rows)+['','## Surgical register lock and oracle comparator scope','','Columns report disabling register updates after the first sentence, opening the lock only on a recognized directive endpoint, and also blocking all new comparator sampling within annotated ordinary assertions. These locks are applied after the native guard has decided whether comparator sampling should be vetoed. The corresponding early-gate interventions are independently tabulated in summary.json.','']+table(sums['post'])
    lines+=['','## Five-update and question-state replay','','Counts are target reversals / all-16. Clean is the matched Log passage. The matrix intervention transplants the first-layer delta-memory matrix only at question entry, preserving the marked passage’s remaining state. Five-update interventions transplant the specified fields at the five aligned fact digits.','']+table(sums['graft'])
    lines+=['','## Collision with an actual source label','','All ordinary assertion headers are identical within a world. In the collision rows, that header equals one of its two candidate sources. Compact removes extra alignment spaces. Unseen uses a seven-letter unrelated header with compact spacing.','']+table(sums['collision'])
    lines+=['','## Additional controls','','The 21-condition search crossed three load restrictions with seven rules for effective write amplitude. Three frozen model seeds gave 63 configuration-by-seed evaluations. Selection used 12 development worlds and maximized worst-marker strict count, worst-marker reversals, then aggregate strict and reversal counts. Ties follow declared arm order. No confirmation or Fresh C examples were used to pick this configuration.','',
    'The first-word whitespace study used 24 worlds × two source orientations × two rule settings × three seeds. Displayed counts are register changes at the first whitespace delimiter, out of 288.','',
    '| Header first word | Title case | Lowercase |','|---|---:|---:|']
    for k in sums['space']:
        if k.istitle():lines.append(f"| {k} | {sum(sums['space'][k])} | {sum(sums['space'][k.lower()])} |")
    lines+=['','Native write-key cosine as an occupancy score, measured on the confirmation panel. A repeated owner is positive. Comparisons to earlier digit keys exclude the first write, which has no preceding key. AUROC is calculated separately within each seed.','']
    for k,vv in over.items():lines.append('* '+k+' — '+', '.join(f'{x:.3f}' for x in vv))
    lines+=['','## Scope of the evidence','','See METHODS.md for the generator, training labels, causal controls, and limitations. Per-world counts and paired intervals are in summary.json.']
    lines+=['','## Selective follow-up','','The secondary screen used the same trained byte controller with 12 probability and native-gain threshold combinations. It prioritized matching both Log reversal and strict counts on the 12 development worlds, then worst-transfer strict and reversal counts. The protocol was added after examining initial confirmation results; subsequent scores on the 48 worlds are follow-up comparisons. The selected probability threshold and maximum native gain were '+str(get('select-choice.json')['best'])+'.',
    '','Mean probability assigned to an ordinary write by the learned controller, ordered by the five factual digits:','']
    for mk in load('gateaudit')[0]:
        a=np.array([[x['p'] for x in d[mk]] for d in load('gateaudit')]).mean((0,1))
        lines.append('* '+mk+' — '+', '.join(f'{z:.2f}' for z in a))
    (P/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    dest=Path('/mnt/data/COG_035_directive_scope.zip')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as f:
        hashes={}
        for p in sorted(P.iterdir()):
            if p.suffix in ('.py','.pt','.md','.json'):
                data=p.read_bytes();hashes[p.name]=hashlib.sha256(data).hexdigest();f.writestr(p.name,data)
        f.writestr('SHA256.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(dest) as f:assert not f.testzip() and all(hashlib.sha256(f.read(n)).hexdigest()==h for n,h in hashes.items())
if __name__=='__main__':run()
