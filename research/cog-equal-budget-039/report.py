from pathlib import Path
import json,numpy as np
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
P=Path(__file__).resolve().parent
PRE=P.parent/'cog-target-write-038'
S=(9503,9517,9533)
def read(p):return json.loads(p.read_text())
def run():
    out={}
    for label in ('audit','fresh'):
        scores={arm:[read((P if arm=='GQA18' else PRE)/f'eval-{arm}-{s}.json')[label] for s in S] for arm in ('HH18','GQA9','GQA18')}
        a=np.stack([np.load(P/f'pred-GQA18-{s}-{label}.npz')['paired'] for s in S]).astype(int)
        b=np.stack([np.load(PRE/f'pred-HH18-{s}-{label}.npz')['paired'] for s in S]).astype(int)
        d=(b-a).sum(0);rng=np.random.default_rng(39100);boot=np.concatenate([d[rng.integers(len(d),size=(128,len(d)))].sum(1) for _ in range(32)])
        out[label]=dict(scores=scores,cog_minus_gqa=int(d.sum()),interval=np.percentile(boot,[2.5,97.5]).tolist())
    arms=['native','L1_owner_key','L1_negative_key','L1_zero_read','L1_double_read','L2_owner_key','L2_negative_key','L2_zero_read','L2_double_read']
    byte=np.concatenate([np.concatenate([np.array(v) for v in read(P/f'byteprobe-{s}.json').values()]) for s in (9731,9743,9769)])
    gold=byte[:,0];pred=byte[:,1:];ok=pred==gold[:,None]
    out['byte']={arm:dict(correct=int(ok[:,i].sum()),repaired=int((~ok[:,0]&ok[:,i]).sum()),broken=int((ok[:,0]&~ok[:,i]).sum())) for i,arm in enumerate(arms)}
    out['alignment']={}
    for weight in ('0.0','0.1','1.0'):
        arr=np.array([list(read(P/f'align-{seed}-{weight}.json').values()) for seed in (9731,9743,9769)])
        rep=[read(P/f'align-repeat-{seed}-{weight}.json') for seed in (9731,9743,9769)]
        out['alignment'][weight]=dict(primary=arr.sum((0,1,2)).tolist(),repeat=np.array([list(v['repeat'].values()) for v in rep]).sum((0,1,2)).tolist(),fresh_c=np.array([v['Fresh C'] for v in rep]).sum((0,1)).tolist())
    (P/'summary.json').write_text(json.dumps(out,indent=2))
    lines=['# COG-039 results','','Both small models have 18 passes and 7.2 million scored targets. COG has 0.86% more parameters.','','| Seed | COG audit | GQA audit | COG fresh | GQA fresh |','|---|---:|---:|---:|---:|']
    for i,s in enumerate(S):
        vals=[out[l]['scores'][a][i]['paired']/30 for l in ('audit','fresh') for a in ('HH18','GQA18')]
        lines.append('| '+str(s)+' | '+' | '.join(f'{v:.2f}%' for v in vals)+' |')
    for l in ('audit','fresh'):
        lines.append(f"\n{l} COG minus GQA paired families out of 9,000 is {out[l]['cog_minus_gqa']}, with conditional paired 95% world interval {out[l]['interval']}.")
    lines+=['','## Frozen byte model','','All counts use 11,520 questions. Owner-key replacements use oracle identities and the original assertion key, including before any revision.','','| Intervention | Correct | Repaired | Broken |','|---|---:|---:|---:|']
    for a,v in out['byte'].items():lines.append(f"| {a} | {v['correct']} | {v['repaired']} | {v['broken']} |")
    lines+=['','## Autonomous alignment training','','| Weight | Primary correct | Other-current | Absent | Reversals | Strict worlds |','|---|---:|---:|---:|---:|---:|']
    for w,v in out['alignment'].items():lines.append('| '+w+' | '+' | '.join(map(str,v['primary']))+' |')
    lines+=['','The six large checkpoints passed hash, native-prediction, expansion and streaming preflight checks. Their full continuation awaits the requested compute choice. The code is supplied in large.py.']
    (P/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    files=[f for f in sorted(P.iterdir()) if f.suffix in ('.py','.json','.md','.npz') or f.name.startswith(('epoch-state-','align-'))]
    dest='/mnt/data/COG_039_equal_budget.zip'
    with ZipFile(dest,'w',ZIP_DEFLATED) as z:
        for f in files:z.write(f,f.name)
        z.writestr('SHA256SUMS',''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n' for f in files))
    with ZipFile(dest) as z:assert z.testzip() is None
if __name__=='__main__':run()
