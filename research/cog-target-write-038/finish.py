"""Verify the finished comparisons and make one downloadable evidence bundle."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json,hashlib
import numpy as np
from summarize import run,read,P
S=(9503,9517,9533)

def paired(fs1,fs2):
    a=np.stack([np.load(f)['paired'] for f in fs1]).astype(int)
    b=np.stack([np.load(f)['paired'] for f in fs2]).astype(int)
    diff=(b-a).sum(0)
    rng=np.random.default_rng(388351)
    boot=np.concatenate([diff[rng.integers(len(diff),size=(128,len(diff)))].sum(1) for _ in range(32)])
    return dict(before=int(a.sum()),after=int(b.sum()),difference=int(diff.sum()),interval=np.percentile(boot,[2.5,97.5]).tolist())

def complete():
    run();summary=read(P/'summary.json')
    for arm in ('GQA9','HH9'):
        for seed in S:
            arch=arm[:-1];ref=np.load(f'/tmp/cog037/audit/96-{arch}-{seed}.npz')
            audit=np.load(P/f'pred-{arm}-{seed}-audit.npz')
            for a,b in [('before','p'),('after','p2'),('targets_before','t'),('targets_after','t2')]:assert np.array_equal(ref[a],audit[b])
    summary['axis10']={f.stem:read(f) for f in P.glob('axis10-*.json')}
    summary['distill']={f.stem:read(f) for f in P.glob('distill-*.json')}
    assert len(summary['distill'])==12 and len(summary['axis10'])==6
    comparisons={}
    for arm in ('weak','strong','shuffle'):
        comparisons['distill-'+arm]=paired([P/f'distill-{s}-control.npz' for s in S],[P/f'distill-{s}-{arm}.npz' for s in S])
    comparisons['axis10']=paired([P/f'axis10-{s}-8.npz' for s in S],[P/f'axis10-{s}-32.npz' for s in S])
    for label in ('fresh','audit'):
        for arm in ('HH9','GQA9'):
            comparisons[f'{label}-{arm}-to-HH18']=paired([P/f'pred-{arm}-{s}-{label}.npz' for s in S],[P/f'pred-HH18-{s}-{label}.npz' for s in S])
    summary['paired_comparisons']=comparisons
    (P/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for seed in S:
        assert list(summary['progress'][f'progress-{seed}'])==list(map(str,range(10,19)))
    lines=['# COG-038 results','','## Seed 9533 causal replay','','Each column scores 1,536 queries. A target-isolated donor retains the queried pair in its original position.','','| Intervention | Correct, original | Correct, repeat |','|---|---:|---:|']
    for arm in ('native','omit','gain','align','norm_only','direction_only','banks','r1','banks_r1'):
        stats=[summary['interventions'][f'diag-{n}-9533']['arms'][arm]['correct'] for n in (379111,388101)]
        lines.append(f'| {arm} | {stats[0]} | {stats[1]} |')
    lines+=['','On the original panel, 82 original absent predictions became correct under omission and 84 new absent errors appeared. On the repeat these counts were 67 and 78. Combined donor matrix and layer-two recurrent replacement is an oracle result. It measures recoverability, and uses knowledge of the queried target.','','## Retrieval after 18 passes','','Paired families correct out of 3,000 per seed. Fresh uses 388181. Audit uses the original held-out families again. All six nine-pass checkpoint predictions matched the original audit files.','','| Seed | Panel | COG, 9 | COG, 18 | GQA, 9 |','|---|---|---:|---:|---:|']
    for s in S:
        for label in ('fresh','audit'):
            vals=[summary['retrieval'][f'eval-{arm}-{s}'][label]['paired'] for arm in ('HH9','HH18','GQA9')]
            lines.append(f'| {s} | {label} | {vals[0]} | {vals[1]} | {vals[2]} |')
    lines+=['','The extended COG configuration bundles additional training, lower learning rate and wider payload. Nine-pass GQA is a historical benchmark. The tenth-pass payload comparison holds rate, batch order and exposure fixed. It reuses the COG-037 narrow checkpoint for 9517 and trains two additional narrow references. Narrow runs used one CPU thread and wide runs used two.','','## Paired comparisons','','Intervals resample families together across all three fixed seeds. Differences count paired families out of 9,000. Direction supervision is evaluated on 388213.','','| Comparison | Before | After | Change | 95% interval |','|---|---:|---:|---:|---|']
    for k,v in comparisons.items():lines.append(f"| {k} | {v['before']} | {v['after']} | {v['difference']} | {v['interval']} |")
    lines+=['','## Byte-passage bridge','','| COG-035 primary panel | Correct / 11,520 | Wrong other-current | Absent | Target reversals / 1,440 | Strict / 720 |','|---|---:|---:|---:|---:|---:|']
    for p in (0,8,32):
        vals=summary['byte'][f'primary-35-{p}']
        lines.append('| '+('Frozen parent' if p==0 else f'Fitted payload {p}')+' | '+' | '.join(map(str,vals))+' |')
    lines+=['','The paired 95% interval for wrong other-current errors at payload 32 minus payload 8 spans −38 to +7 on the primary panel, and −34 to +7 on the repeat. The 035 bridge provides no demonstrated reduction over the original frozen parent. See summary.json for all controllers, world clusters, added header checks, calibration and per-seed counts. METHODS.md defines all metrics and donor operations.']
    (P/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    files=[p for p in sorted(P.iterdir()) if p.suffix in ('.py','.md','.json','.npz') or (p.suffix=='.pt' and (p.name.startswith('baseline18-') or p.name.startswith('byte-')))]
    dst=Path('/mnt/data/COG_038_target_write_evidence.zip')
    with ZipFile(dst,'w',ZIP_DEFLATED,compresslevel=5) as z:
        for p in files:z.write(p,p.name)
        z.writestr('SHA256SUMS',''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in files))
    with ZipFile(dst) as z:assert z.testzip() is None
if __name__=='__main__':complete()
