from pathlib import Path
import json
def pct(x):return f'{100*x:.2f}'
def main():
    stage=Path(__file__).resolve().parents[1]
    out=stage/'external'
    d=json.loads((out/'DECISION.json').read_text())
    base=stage/'dwie-benchmark/cog-real-relations'
    b=json.loads((base/'PROFILE.json').read_text())
    a=d['baseline_means'];m=d['readout_means'];contrast=d['near_minus_endpoints']
    names={'base':'Original local scorer','endpoints':'Endpoint-only residual',
           'near':'Two nearby sentences','far':'Two distant sentences'}
    gate_lines='\n'.join(f"- {'Pass' if status else 'Fail'}: {name.replace('_',' ')}" for name,status in d['gates'].items())
    nearby=d['default']=='nearby'
    decision="Admit the nearby-sentence readout under the registered test gate." if nearby else "Keep the endpoint-only scorer as the default. Do not require sentence routing in hardware."
    gap=d['local_minus_attention']['F1']
    top=d['longest_doc_band']; lat=top['latency_ms']
    table='\n'.join(f"| {names[k]} | {pct(v['F1'])} | {pct(v['precision'])}% | {pct(v['recall'])}% | {pct(v['disjoint_sentence_recall'])}% |" for k,v in m.items())
    att=b['arms']['attention'][-1];loc=b['arms']['local'][-1]
    ratio=att['p50_ms'][-1]/loc['p50_ms'][-1]
    delta=contrast['disjoint_sentence_recall'];deltaF=contrast['F1']
    doc=f"""# COG-DWIE-001: independent news-article qualification

**Decision: {decision}** This closes the comparison
of the two scoring designs, not qualification of COG as a competitive
extractor or as a safe persistent-memory writer.

## Data custody and test setup

All **802** DWIE Deutsche Welle article bodies matched the original
article hashes and annotated character offsets. I verified the
[DFKI text mirror](https://huggingface.co/datasets/DFKI-SLT/DWIE/tree/4c7962803a9764b8ea5672dfcfbf3b0d62a77877)
against the [original source manifest and annotations](https://github.com/klimzaporojets/DWIE/tree/575e0be3e6f980b77152f587b26530082f94a6c1).
I used 614 official training articles for fit, 88 for model selection,
and all 100 official test articles. There were 2,683 unique directed
test triples; 1,301 met the registered disjoint-sentence criterion.
54 of the 5,433 test mention spans did not map to a single span in the
fixed tokenization. No answer or triple was dropped for this reason.
The overall denominator includes the label not seen in training.

Six matched from-scratch encoder fits, nine matched frozen-encoder
readout fits, and three base replays. Checkpoints and thresholds were
chosen on dev. No supplied entity mentions, addresses, or evidence
sentences enter inference. This tests architecture after training on a
different real corpus; it is not zero-shot transfer of weights from
Wikipedia. See the [locked protocol](PREREG.md).

## Results

The local encoder scored **{pct(a['local']['F1'])} F1** vs.
**{pct(a['attention']['F1'])}** for matched full self-attention,
a gap of **{pct(gap['delta'])} points**
(paired document bootstrap: {pct(gap['document_bootstrap_95'][0])}
to {pct(gap['document_bootstrap_95'][1])}, conditional on the three fits).
The frozen local proposals exposed both endpoints of
{pct(a['local']['proposal_recall_ceiling'])}% of reference triples vs.
{pct(a['attention']['proposal_recall_ceiling'])}% for the attention models.
This was not a comparison with a modern pretrained model.

| Fixed local proposals and scorer | Triple F1 | Precision | Recall | Cross-sentence recall |
| --- | ---: | ---: | ---: | ---: |
{table}

Nearby minus endpoint-only: **{pct(deltaF['difference'])} F1 points**
(95% paired interval {pct(deltaF['95_pct'][0])} to {pct(deltaF['95_pct'][1])});
**{pct(delta['difference'])} points** for cross-sentence recall
(interval {pct(delta['95_pct'][0])} to {pct(delta['95_pct'][1])}).
These intervals resample test documents while holding fitted seeds fixed.

## Predeclared selection gate and hardware measurements

{gate_lines}

On {top['words'][0]}–{top['words'][1]} benchmark tokens, one CPU thread
on AMD EPYC 9V74, batch one, the endpoint-only median was
**{lat['endpoints']['p50']:.2f} ms** and nearby was **{lat['near']['p50']:.2f} ms**
({pct(d['overhead_ratio'])}% overhead, p95 {lat['endpoints']['p95']:.2f}
and {lat['near']['p95']:.2f} ms). This band had a median of
{top['entity_pair_p50']:.0f} ordered candidate pairs.
In a separate base-encoder benchmark on the longest documents, local was
{loc['p50_ms'][-1]:.2f} ms vs. {att['p50_ms'][-1]:.2f} ms for matched full
attention, or **{ratio:.2f}×** lower request time. These are measured
CPU results at different achieved quality, not accelerator data or
matched-quality throughput. The residual scorer still evaluates all
ordered entity pairs.

## What to change next

Do not treat mandatory sentence proximity as the solution to relational
reasoning. Improve the pair scorer against a practical pretrained
raw-document reference before changing persistent writes. Then
measure whether bounding candidate-pair fanout preserves recall.
The DWIE authors provide a joint extraction implementation and BERT
configs; no ready-to-run task checkpoint from their repository was
confirmed in this turn. Their paper uses its own scorer, so published
numbers are not used as a head-to-head baseline here.

[Replay and data provenance](REPLAY.md). The private handoff includes
the learned checkpoints, per-document predictions, source verification
receipt, and logs, without redistributing article text.
"""
    (out/'REPORT.md').write_text(doc)
if __name__=='__main__':main()
