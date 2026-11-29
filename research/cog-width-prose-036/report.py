from pathlib import Path
import hashlib,itertools,json,zipfile
import numpy as np
P=Path(__file__).resolve().parent;seeds=(9731,9743,9769);marks=('Log','Desk','Local file','Daily memo','Weather report')
def read(f):return json.loads((P/f).read_text())
def write(f,x):(P/f).write_text(json.dumps(x,indent=2))
def fmt(x):return ' / '.join(map(str,x))
def pack(dest,items):
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        manifest={}
        for p,k in items:
            b=p.read_bytes();manifest[k]=hashlib.sha256(b).hexdigest();z.writestr(k,b)
        z.writestr('SHA256.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
def generate():
    d={'models':{},'paired':{},'segments':{},'qa':{},'counts':{},'arbitration':{},'parameter_count_controls':{}};records={}
    for ch,a in [(0,24),*itertools.product((128,384),(24,96))]:
        ds=[read(f'confirm-{s}-{ch}-{a}.json') for s in seeds];name=f'{ch}/{a}'
        scores=np.array([[ [v['scores'][m] for m in marks][i] for i in range(len(marks))] for v in ds]);records[name]=scores
        r={'scores':dict(zip(marks,scores.sum((0,2)).tolist())),'total':scores.sum((0,1,2)).tolist(),'seed_totals':scores.sum((1,2)).tolist()}
        if ch:
            params=[read(f'back-{s}-{ch}-{a}.json') for s in seeds];r['params']=params[0]['parameters'];r['training_bytes']=[v['bytes'] for v in params];g=np.array([v['geometry'] for v in ds]);r['min_eigenvalue']=g[...,0].min().item();r['effective_rank']=g[...,1].mean().item();r['extra_key_energy']=g[...,2].mean().item()
        else:r['params']=1089150
        pairs=np.array([pair for v in ds for _,pair in v['counts']]);r['count_pairs']=int((pairs[...,0]+48==pairs[...,1]).all(1).sum());r['count_forced_pairs']=int((pairs[...,0]==pairs[...,2]).all(1).sum())
        d['models'][name]=r
    for target,ref in [('384/96','128/24'),('128/96','128/24'),('384/24','128/24'),('384/96','384/24'),('384/96','0/24')]:
        delta=records[target]-records[ref];z=delta.sum((0,1));ix=np.random.default_rng(36648).integers(len(z),size=(10000,len(z)))
        d['paired'][target+' minus '+ref]={'delta':z.sum(0).tolist(),'conditional_95':np.percentile(z[ix].sum(1),[2.5,97.5],axis=0).T.tolist(),'seed_deltas':delta.sum((1,2)).tolist()}
    for a,w in itertools.product((24,96),(0,1)):
        ds=[read(f'w-{s}-{a}-{w}.json') for s in seeds]
        d['parameter_count_controls'][f'{a}/{w}']={'params':ds[0]['64']['params'],'scores':{m:np.array([v['confirm'][m] for v in ds]).sum((0,1)).tolist() for m in marks},'bytes':[v['64']['bytes'] for v in ds]}
    for m in ('Desk','Local file','Daily memo'):
        ds=[read(f'segment-{s}.json')[m] for s in seeds];d['segments'][m]={k:np.array([v[k] for v in ds]).sum((0,1)).tolist() for k in map(str,range(8))};d['segments'][m]['max_replay_error']=max(v['error'] for v in ds)
    for name in ('033','035'):
        for case in ('evidence','swapped'):
            r=[v for s in seeds for v in read(f'qa-{s}.json')[name+'-'+case]];d['qa'][name+' '+case]={'em':sum(v['em'] for v in r),'f1':np.mean([v['f1'] for v in r]),'gold_nats_per_byte':sum(v['nll'] for v in r)/sum(v['bytes'] for v in r)}
        rows=[v for s in seeds for v in read(f'count-{s}.json')[name]]
        d['counts'][name]={k:sum(all(z[k]==z['y']+offset for z in v['pair']) for v in rows) for k,offset in [('open',48),('forced',0),('lexical',0)]}
        rows=[v for s in seeds for v in read(f'arbitration-{s}.json')[name]]
        d['arbitration'][name]={}
        for style in rows[0]:
            x=np.array([v[style] for v in rows]);ok=x[...,0]+48==x[...,1];d['arbitration'][name][style]={'paired_rules_out_of_432':int(ok.reshape(-1,2).all(1).sum()),'all_eight_out_of_108':int(ok.all(1).sum())}
    for ch,a in ((128,24),(384,96)):
        rows=[v for s in seeds for v in read(f'wideqa-{s}-{ch}-{a}.json')];d['qa'][f'{ch}/{a} evidence']={'em':sum(v['em'] for v in rows),'f1':np.mean([v['f1'] for v in rows])}
    assert all(v['chunk_error']<.002 for v in read('verification.json')) and len(read('verification.json'))==12
    write('summary.json',d)
    lines=['# COG-036 matched width and prose results','','24 trained continuations across two families, four configurations per family and three seeds. The primary comparison below widens the recurrent backbone. The separate terminal feed-forward controls and all per-marker, per-seed and paired results are in summary.json. All trained variants within a seed saw the same 64 worlds and eight full prompts per world.','','## Independent 48-world confirmation','','Each cell shows acquisition / reversals / strict worlds. The five-marker aggregate denominators are 5,760 / 1,440 / 720. Per-marker denominators are 1,152 / 288 / 144. Conditions are paired within worlds and seeds.','','| Recurrent width / address dimensions | Parameters | All markers | Log | Desk | Local file | Daily memo | Weather report |','|---|---:|---|---|---|---|---|---|']
    for k,r in d['models'].items():
        lines.append('| '+('Frozen COG-033' if k=='0/24' else k)+' | '+str(r['params'])+' | '+fmt(r['total'])+' | '+' | '.join(fmt(r['scores'][m]) for m in marks)+' |')
    lines+=['','The combined expansion changed immediate acquisition by 0, target reversals by +4, and strict worlds by +3. The respective paired 95% intervals were [−26, +26], [−2, +12], and [−1, +7]. All three extra strict successes occurred on Log. The intervals resample worlds with the three seeds held fixed. This experiment used a warm-started continuation with frozen endpoint components and a short token budget.','',
    '| Width / addresses | Effective rank of four owner write keys | Smallest measured Gram eigenvalue | Mean fraction of key energy in added coordinates |','|---|---:|---:|---:|']
    for k,r in d['models'].items():
        if 'effective_rank'in r:lines.append('| '+k+' | '+f"{r['effective_rank']:.3f} | {r['min_eigenvalue']:.4f} | {r['extra_key_energy']:.3f} |")
    lines+=['','## Causal replay','','Each cell shows target reversals / strict worlds. Clean writes are taken from the matched Log passage. The remainder of the state for the question comes from the marked passage.','','| Marker | Native | Header only | Five digits only | Header and digits | All other bytes only | All non-digits | Digits and other bytes | Entire matrix history |','|---|---|---|---|---|---|---|---|---|']
    for m,r in d['segments'].items():lines.append('| '+m+' | '+' | '.join(fmt(r[str(k)]) for k in (0,1,2,3,4,5,6,7))+' |')
    lines+=['','## Prose QA','','The SQuAD v1.1 dev panel includes 96 questions from 48 articles, repeated on three seeds. Greedy generation uses the full vocabulary. The count intervention uses 36 questions from 15 articles with an original and edited answer of two or three. A paired success requires answering correctly under both texts.','',
    '| Model / evidence | Exact out of 288 | Mean token F1 | Gold nats/byte |','|---|---:|---:|---:|']
    for k,r in d['qa'].items():lines.append('| '+k+' | '+str(r['em'])+' | '+f"{r['f1']:.4f} | "+str(round(r['gold_nats_per_byte'],4) if 'gold_nats_per_byte'in r else '—')+' |')
    lines+=['','Neither sized continuation solved any of 108 two-versus-three count pairs, even with output restricted to four digits. The sentence-overlap reference solved all 36 distinct pairs on this deliberately easy subset. On the two-source probes, both COG-033 and COG-035 scored 0/108 on the strict test for each directive treatment. This test crosses presentation order, the trusted source and source-to-value assignment. A prose directive yielded some correct reversals in isolation (22/432 for COG-033 and 19/432 for COG-035), but these did not survive all eight conditions. The masked rule serves as an ambiguity control.','','## Reproduction','','Read METHODS.md and run datasets036.py to restore the public text. Checkpoint archives contain exact PyTorch state dictionaries and a SHA-256 manifest.']
    (P/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    dst=Path('/mnt/data');loc='research/'+P.name+'/'
    files=[(p,loc+p.name) for p in P.iterdir() if p.suffix in ('.md','.json','.py') and p.name not in ('fixtures.json','devpanel.json','counts.json')]
    for s in seeds:
        p=P.parent/'cog-endpoint-distill-033'/f'COG033-{s}.pt';files.append((p,'research/cog-endpoint-distill-033/'+p.name))
    for folder,panels in [('cog-directive-scope-035',('screen.json','confirm.json','last-panel.json')),('cog-clause-frame-034',('worlds.json','panel2.json','panel3.json'))]:
        for panel in panels:files.append((P.parent/folder/panel,'research/'+folder+'/'+panel))
    pack(dst/'COG_036_evidence.zip',files)
    for ch,a in itertools.product((128,384),(24,96)):
        path=dst/f'COG_036_checkpoints_{ch}_{a}.zip'
        items=[(p,loc+p.name) for p in sorted(P.glob(f'back-*-{ch}-{a}.pt'))];assert len(items)==3
        if path.exists():
            with zipfile.ZipFile(path) as z:assert json.loads(z.read('SHA256.json'))=={k:hashlib.sha256(p.read_bytes()).hexdigest() for p,k in items}
        else:pack(path,items)
if __name__=='__main__':generate()
