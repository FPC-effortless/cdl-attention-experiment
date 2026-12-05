import json,hashlib,zipfile
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=read('results/metrics.json'); h=read('results/manifest.json'); o=read('results/OVERLAP.json')
lines=['# COG-GROUNDED-READER-002: evidence-grounded reading reference','',
 'The previous CLARK-News tests combined retrieval and reading and had little power to assess revision. This test isolates supplied-passage reading with real Wikipedia paragraphs and human-written [Quoref questions](https://aclanthology.org/D19-1606/). It is not a dated revision benchmark.', '',
 f"All {h['num_questions']:,} official development questions, {h['num_contexts']} paragraphs and {h['num_articles']} article entries were evaluated. No held-out test was opened, no training was run and no gold answer positions or answer strings entered model inference.",'',
 'Frozen [MiniLM/SQuAD2](https://huggingface.co/deepset/minilm-uncased-squad2), pinned revision and weights in manifest. Same span scoring, first window vs all windows vs authentic paragraph from a different article of near-matched token length. Official Quoref scorer, exact match and F1. One output span permitted by the head.','',
 '| Evidence/coverage | Correct | Exact match | F1 |','|---|---:|---:|---:|']
for k,l in [('first','Correct paragraph, first window'),('all','Correct paragraph, all windows'),('mismatch','Different article, all windows')]:
 v=m[k]['overall'];lines.append(f"| {l} | {v['exact']}/{v['n']} | {v['em']:.2f}% | {v['f1']:.2f}% |")
v=m['paired_em_differences']['mismatch']; f=m['paired_em_differences']['first'];a=m['all']
lines+=['',f"Correct evidence increased EM by {v['pp']:.2f} percentage points, article-cluster paired 95% interval [{v['cluster_ci_95'][0]:.2f}, {v['cluster_ci_95'][1]:.2f}]. All vs first window: {f['pp']:+.2f} points, paired interval [{f['cluster_ci_95'][0]:.2f}, {f['cluster_ci_95'][1]:.2f}].",
 f"Single-span questions: {a['single']['exact']}/{a['single']['n']}; multi-span: {a['multi']['exact']}/{a['multi']['n']}. After excluding near matches against the local COG SQuAD/DWIE input copies or Quoref train, {a['overlap_screened']['exact']}/{a['overlap_screened']['n']} were correct. The screen is not a claim that public MiniLM's entire pretraining corpus was disjoint.",
 '',f"Reference admission (≥30% EM and ≥20-point gap over context mismatch): **{'PASS' if m['admit_reference'] else 'FAIL'}**. This is an unmatched reference, not a COG result and not a quality, latency or W-SPU claim.",
 '', 'StreamingQA alternative screen: author-valid MD5 3570fbba6e2630e0c2bff03b150f9230; none of the 9,939 valid questions are marked written. No StreamingQA evaluation labels were opened. Quoref supplies the missing human-authored supplied-evidence reading stage, not a replacement time-revision benchmark.',
 '', 'Next stage: re-use the frozen COG cores/readouts on this benchmark, as described in FOLLOWUP.md, before training new JEPA, memory-write or decoder variants.']
Path('REPORT.md').write_text('\n'.join(lines)+'\n')
files=['PROTOCOL.md','REPLAY.md','REPORT.md','FOLLOWUP.md','run.py','score.py','pack.py','verify_result.py','audit_overlap.py','followup_cog.py','mismatch_map.py','results/MISMATCH.json','official_quoref.py','official_drop.py','run.log','score.log','results/manifest.json','results/metrics.json','results/OVERLAP.json','results/predictions.jsonl']
Path('SHA256SUMS').write_text(''.join(f'{sha(p)}  {p}\n' for p in files))
archive=Path('COG-GROUNDED-READER-002.zip')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
 for p in files+['SHA256SUMS']:z.write(p)
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 for line in z.read('SHA256SUMS').decode().splitlines():
  h,p=line.split('  ',1);assert hashlib.sha256(z.read(p)).hexdigest()==h
print(sha(archive),archive.stat().st_size)
