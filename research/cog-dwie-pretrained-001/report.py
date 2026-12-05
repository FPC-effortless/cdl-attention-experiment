import hashlib,json
from pathlib import Path
def data(name):return json.loads(Path(name).read_text())
def pc(x):return f'{100*x:.2f}'
def main():
    r=data('RESULTS.json');m=data('COMPARISON.json');p=data('PROFILE-paired.json')
    size=Path('weights/model.safetensors').stat().st_size
    diag=data('DIAGNOSTIC.json')['means']
    peak={k:data(f'PROFILE-{k}.json')['process_peak_rss_kib']/1024 for k in ('minilm','cog')}
    f=m['means'];gap=m['minilm_minus_cog']['F1']
    fit=r['fits']['107'];q=p['quantiles']['3'];budget=q['models'];rng=q['tokens']
    signs='higher' if gap['gap']>0 else 'lower'
    sampled=''
    for k,x in p['quantiles'].items():
        a,b=x['tokens'];c=x['models']['cog'];t=x['models']['minilm']
        sampled+=f"| {a}–{b} | {c['median_ms']:.2f} | {t['median_ms']:.2f} | {c['p95_ms']:.2f} | {t['p95_ms']:.2f} |\n"
    p_size=(Path('../cog-real-relations-002/dwie-benchmark/cog-real-relations/local-107.pt').stat().st_size+
            Path('../cog-real-relations-002/dwie-benchmark/cog-real-relations-002/endpoints-107.pt').stat().st_size)
    text=f"""# COG-DWIE-PRETRAINED-001: comparison with a frozen MiniLM reference

Three learned extraction heads on pinned frozen MiniLM, evaluated with the
same scorer and all 100 official Deutsche Welle test articles used for
[the endpoint-only COG decision](../cog-dwie-001/REPORT.md). This is a
practical pretrained comparator, not a parameter-matched ablation or a
leaderboard claim. Neither model receives test entity spans, candidates
or evidence locations.

## Measured quality

| Model | Relation micro-F1 | Precision | Recall | Cross-sentence recall |
| --- | ---: | ---: | ---: | ---: |
| MiniLM + learned heads | {pc(f['minilm']['F1'])} | {pc(f['minilm']['precision'])}% | {pc(f['minilm']['recall'])}% | {pc(f['minilm']['cross_sentence_recall'])}% |
| COG endpoint scorer | {pc(f['cog-endpoints']['F1'])} | {pc(f['cog-endpoints']['precision'])}% | {pc(f['cog-endpoints']['recall'])}% | {pc(f['cog-endpoints']['cross_sentence_recall'])}% |

MiniLM was **{pc(abs(gap['gap']))} F1 points {signs}** at the tested operating
points (paired document-bootstrap 95% interval for MiniLM minus COG:
**{pc(gap['paired95'][0])} to {pc(gap['paired95'][1])}**).
MiniLM's predicted spans provided both endpoints of
{pc(m['proposal_recall_ceiling'])}% of annotated relations; the prior
COG value was 68.15%. Accuracy uses identical test relation keys, though
the encoder, pretraining exposure and training budgets differ.

The MiniLM encoder has {r['n_pretrained']:,} frozen parameters and the
trained extraction head has {fit['trainable']:,}. Feature alignment missed
{sum(x['missing_wordpiece'] for x in r['dataset_custody']):,} of
{sum(x['tokens'] for x in r['dataset_custody']):,} token positions across
train, dev and test. Unaligned input words map to zero vectors, not
annotated representations. The public model revision was fixed before
training. Checkpoint and classification threshold selection used dev
only. Raw article text and frozen contextual vectors are not archived.

## Matched reachability diagnostic

On gold relations whose endpoints could be resolved from **both models'
predicted spans**, MiniLM recovered **{pc(diag['minilm_recall_jointly_reachable'])}%**
and COG recovered **{pc(diag['cog_recall_jointly_reachable'])}%**. On the
cross-sentence part of that intersection, the respective recalls were
**{pc(diag['minilm_recall_joint_cross'])}%** and
**{pc(diag['cog_recall_joint_cross'])}%**. This subset is constructed
after predictions for diagnosis only. It does not hold all candidates
or the learned heads fixed, so it motivates a same-proposal scorer
comparison rather than proving a causal mechanism.

## Complete request measurements

Seed 107, one CPU thread, one article per request, 12 held-out articles
per length band, three interleaved repetitions per article. MiniLM
recomputes all contextual windows. Both include token feature
preparation, learned entity prediction, pair scoring and result
materialization. Disk, model-loading and label-only evaluation are
excluded. Times in milliseconds. Largest-band endpoints are {rng[0]}
and {rng[1]} tokens.

| Article tokens | COG p50 | MiniLM p50 | COG p95 | MiniLM p95 |
| --- | ---: | ---: | ---: | ---: |
{sampled}
In the largest band, the MiniLM-to-COG median ratio was
**{budget['minilm']['median_ms']/budget['cog']['median_ms']:.2f}×**.
The process-level peak RSS in separate runs was **{peak['cog']:.1f} MiB
COG vs. {peak['minilm']:.1f} MiB MiniLM**. That includes the Python runtime,
libraries, model loading and the held-out input objects; it is not
activation-only or a matched-quality memory benchmark. The underlying
model files were {p_size/1024**2:.2f} MiB for the two COG state dictionaries,
and {size/1024**2:.2f} MiB for MiniLM's base model before its learned head.
These are CPU measurements, not a silicon or GPU result.

## Decision and scope

Keep the qualified COG endpoint-only architecture as the low-cost
candidate and do not promote either extractor to persistent-memory
writes from these scores. Treat the practical reference as a measured
quality/cost comparison, not a claim about Transformer subclasses.
First hold the predicted COG entity proposals fixed and test a stronger
relation training objective with no pretrained encoder in the deployed
student. Identify whether it improves the cross-sentence slice. Then
measure the quality lost at a trained pair-candidate gate and use that
result to choose between dense scoring and a bounded fallback. Preserve
an additional untouched corpus for any stronger release claim.

[Reproduction instructions](REPLAY.md). Exact trained heads and
predictions are in the owner-only handoff. The released frozen encoder
can be reacquired from its pinned source and verified with the published
checksums.
"""
    Path('REPORT.md').write_text(text)
if __name__=='__main__': main()
