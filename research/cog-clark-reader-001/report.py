"""Render the locked comparison without selecting an arm from the test set."""
import json,statistics as S
from pathlib import Path
p=Path('evidence')
r=json.loads((p/'RESULTS.json').read_text());m=json.loads((p/'SUMMARY.json').read_text())
w=json.loads((p/'FULL_ARTICLE_COVERAGE.json').read_text())
qf=p/'SQUAD_VALIDATION.json'
qd=json.loads(qf.read_text()) if qf.exists() and qf.stat().st_size else None
valnote=("On the SQuAD validation positives both readers got exactly "
         + str(sum(v['em'] for k,v in qd.items() if k.startswith('liquid')))
         + "/" + str(sum(v['n'] for k,v in qd.items() if k.startswith('liquid')))
         + " exact spans across the three seeds. These were answer-containing validation windows, selected using the same SQuAD supervision used to select the epoch; this is a diagnostic, not an independent benchmark."
         if qd else "")
n=m['max_margin']['n_pairs']; assert n==492
lines=[]
for agg in ('max_margin','rank1'):
 for a in ('liquid','gru'):
  z=m[agg]['arms'][a];label='COG-Liquid' if a=='liquid' else 'GRU'
  v=lambda k: '/'.join(map(str,z[k]))
  lines.append(f"| {label}, {agg} | {v('paired_changed_both')} | {v('paired_changed_before')} | {v('changed_em')} | {v('stable_em')} | {v('paired_changed_stale')} |")
d=m['max_margin']; cr=d['arms']['liquid']; gr=d['arms']['gru']; ci=d['paired_both_cog_minus_gru_ci95']; diff=100*(S.mean(cr['paired_changed_both'])-S.mean(gr['paired_changed_both']))/n
s=f"""# COG-CLARK-READER-001: Frozen-backbone open-answer transfer

**Decision: Do not use this readout for memory revision.** It fails to recover both answers on almost all changes. Fix evidence transfer and answer readout before comparing persistent update policies. Neither permanent memory writes nor hardware changes were authorized by this result. The test does not rule out trainable, end-to-end COG or establish competitiveness against a production Transformer.

## Evidence from published news
The [CLARK-News release](https://aclanthology.org/2025.findings-naacl.168/) contains published coverage and annotator-linked articles. Its questions are generated from Wikidata relations, not posed independently by humans. No synthetic conversations were included. On {r['clark_instances']} mapped open-answer observations spanning six dates, the fixed lexical ranker returned the same articles to COG-Liquid and a size-matched GRU. No multiple-choice answers, evidence labels, returned answer labels, or gold spans were fed to either at test time. The frozen backbones each saw 33,996,800 target tokens during their original training. COG-Liquid is a hybrid with sliding attention, not an attention-free architecture. Six identical-design span heads were trained on 3,072 [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) windows with article-disjoint 384-window validation; no head fit on CLARK.

Cells give raw correct counts for seeds **17 / 29 / 43**, not independent test sets. “Stale” means the previous canonical answer was emitted after a change, whether or not the reader got it right earlier.

| Frozen model and evidence choice | Both sides correct / {n} | Earlier answer correct / {n} | Updated answer correct / {n} | Stable snapshot correct / 529 | Stale outputs / {n} |
|---|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

The primary top-five max-margin COG-minus-GRU difference on complete changed pairs was **{diff:+.3f} percentage points**, with descriptive question-clustered interval **[{100*ci[0]:+.3f}, {100*ci[1]:+.3f}]** conditional on these three seeds. When neither reader succeeds, a degenerate interval is a floor effect, not evidence of architectural equivalence. Top-one is the prespecified aggregation sanity check. Top-five max-margin is over the score for the selected answer relative to the same passage's null score; not thresholded and not calibrated.

## What failed before memory could be tested
{valnote}

- Gold-linked articles appeared on **both** sides in {d['n_pairs_both_annotated_articles_top5']}/{n} transitions. The normalized canonical strings appeared on both sides in **{w['changed']['both_literal']}/{n}** across the full top-five articles and **{d['n_pairs_both_literal_top5']}/{n}** in the selected 192-token windows. Article annotation is not a guarantee that the release's canonical answer can be copied verbatim. This is a label-side coverage diagnostic, not a model score or a test-time oracle.
- Among updated-answer snapshots, the string was present in a selected window in {r['arms']['liquid-17-max_margin']['metrics']['changed']['literal_present']}/{n}, yet the readers rarely extracted it. Both evidence packing and answer competence are barriers; neither can be diagnosed solely from article recall.
- Both dates were handled as independent reads. This is an answer-readiness test and does **not** demonstrate or refute persistent COG revision. Strong next control: a trained open-answer reader with the same chronological input and honest passage coverage, before introducing any persisted-state comparison. Exact benchmark matching and practical valid-alias or grounded generative evaluation should remain separate.
- No latency claim: batch/cache settings in this harness were selected for experiment throughput, not complete requests. No new backbone training, GPU use, or chip changes.

[Prior evidence intake](https://github.com/FPC-effortless/cdl-attention-experiment/blob/8260b2e64feef9bb0749fea6891f4b277af62ff2/research/cog-clark-intake-001/REPORT.md) · [Original checkpoint run](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46564856445) · [Replay](REPLAY.md)
"""
Path('REPORT.md').write_text(s)
