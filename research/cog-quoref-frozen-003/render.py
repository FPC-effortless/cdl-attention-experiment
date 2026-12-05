import hashlib, json, zipfile
from pathlib import Path
p=Path
base=p('..')
r=json.loads(p('VERIFIED_REPLAY.json').read_text())
a=r['metrics']
arms=['main','future_tokens','future_latent']
labels=['Plain COG','Future-token control','JEPA future-latent']
seeds=(17,29,43)
n=2418
fmt=lambda m:f"{m['exact']:,} ({m['em']:.2f}%)"
lines=[
 '# COG-QUOREF-003: can frozen COG answer from a supplied real passage?', '',
 '## Decision',
 ('At least one arm passed all three seeds.' if r['admitted_for_revision'] else
  'No configuration passed the reading gate. Do not move to persistent-memory revision or W-SPU qualification on these checkpoints. Develop a competent single-snapshot evidence reader using authentic question/passage supervision before changing memory.'),'',
 '## Experiment','',
 'Replayed the nine 1.70M-parameter attention-free COG-JEPA-001 cores and their matching, previously trained SQuAD readouts on NVIDIA RTX PRO 6000 Blackwell. No new optimizer steps. The 2,418 human-written [Quoref](https://aclanthology.org/D19-1606/) official development questions were each read with both their author-supplied paragraph and the identical deterministic length-matched unrelated paragraph used in the prior reference. All 192-token windows were traversed without gold span placement, retrieval labels, metadata hints or supplied answer values. The readout predicts one span. Quoref hidden test was not opened.',
 '',
 '## Official Quoref exact match and F1','',
 'Exact-match cells are counts (percentages), each out of 2,418. The F1 column uses correct context and all windows.',
 '',
 '| Arm | Seed | Correct passage, all windows | Correct passage, first window | Unrelated passage | F1 | Correct evidence gain, pp (95% article-cluster interval) |',
 '|---|---:|---:|---:|---:|---:|---:|']
for arm,label in zip(arms,labels):
 for s in seeds:
  v=a[f'{s}-{arm}']; c=v['paired_em_differences']['mismatch']
  lines.append(f"| {label} | {s} | {fmt(v['all']['overall'])} | {fmt(v['first']['overall'])} | {fmt(v['mismatch']['overall'])} | {v['all']['overall']['f1']:.2f}% | {c['pp']:.2f} [{c['cluster_ci_95'][0]:.2f}, {c['cluster_ci_95'][1]:.2f}] |")
lines += ['', 'Reading gate fixed before scoring: ≥30% exact match and ≥20 percentage points over unrelated context, in every seed for at least one training arm. The report keeps all nine paired seeds rather than ranking small differences at floor. The JSON includes the 2,410-question overlap-screened view and the single- and multi-span strata.',
 '', 'Prior external MiniLM answered 787/2,418 with the supplied passage and 1/2,418 with the unrelated passage. It is an answerability reference, not a parameter-, pretraining- or window-matched model comparison. This test diagnoses this COG core/readout combination; it does not resolve whether the representation, supervision or head is the limiting component. Evaluation uses supplied paragraphs and does not measure retrieval, factual revision, continued state utility, or deployment latency.',
 '', '## Reproduction',
 '', 'See the inherited COG-GROUNDED-READER-002 PROTOCOL.md, REPLAY.md and FOLLOWUP.md. The frozen runner is the inherited followup_cog.py at commit 03d7211d2fa8f28e3f79f200655d2a049cc04f9f. Rebuild the control mapping with the pinned MiniLM tokenizer. Run the local collect_quoref.py from a sibling frozen-replay folder of the inherited benchmark, with the original artifact shape, exact dataset and previously archived COG-JEPA-001 cores/readouts. Input, runner and head hashes and final aggregate metrics are included. Raw predictions and checkpoint archives are not published.']
p('REPORT.md').write_text('\n'.join(lines)+'\n')
filemap={'REPORT.md':p('REPORT.md'),'collect_quoref.py':p('collect_quoref.py'),'render.py':p('render.py'),
 'VERIFIED_REPLAY.json':p('VERIFIED_REPLAY.json'),'COG-QUOREF-003-replay.zip':p('COG-QUOREF-003-replay.zip')}
for name in ('followup_cog.py','score.py','official_quoref.py','official_drop.py','mismatch_map.py','PROTOCOL.md','REPLAY.md','FOLLOWUP.md','results/OVERLAP.json','results/MISMATCH.json'):
 filemap['reference/'+name]=base/name
manifest=''.join(f"{hashlib.sha256(v.read_bytes()).hexdigest()}  {k}\n" for k,v in sorted(filemap.items()))
path=p('COG-QUOREF-003-handoff.zip')
with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
 for k,v in sorted(filemap.items()): z.write(v,k)
 z.writestr('SHA256SUMS',manifest)
with zipfile.ZipFile(path) as z:
 assert z.testzip() is None
 for l in z.read('SHA256SUMS').decode().splitlines():
  h,k=l.split('  ',1); assert hashlib.sha256(z.read(k)).hexdigest()==h
print(hashlib.sha256(path.read_bytes()).hexdigest(),path.stat().st_size)
