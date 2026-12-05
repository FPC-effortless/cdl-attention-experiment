import json
from pathlib import Path
def r(f): return json.loads(Path(f).read_text())
def pp(x):return f'{x*100:.2f}'
def main():
    x=r('RESULTS.json');v=r('PROFILE.json')['results']['3'];f=r('FITS.json')
    m=x['arms'];d=x['distill_minus']['gold'];s=x['distill_minus']['shuffled']
    names={'gold':'True labels only','distill':'True labels + teacher','shuffled':'True labels + mispaired teacher'}
    table='\n'.join(f"| {names[a]} | {pp(z['F1'])} | {pp(z['precision'])}% | {pp(z['recall'])}% | {pp(z['cross_sentence_recall'])}% |" for a,z in m.items())
    def ci(a):return ' to '.join(pp(t) for t in a['paired95'])
    decision="Advance this recipe to an untouched corpus before any promotion." if x['registered_gate_passed'] else "Keep true-label supervision as the default. This teacher recipe did not earn a change to COG."
    same="the inference graph and deployed parameter count are identical for all arms"
    heads={p['trainable'] for seed in f['seed_fits'].values() for p in seed.values()};assert len(heads)==1
    doc=f"""# COG-NEXUS-DISTILL-001: can a training-only teacher improve relations?

**Decision: {decision}** The comparison tests a training signal,
not a new Nexus backbone, JEPA, actual text compression, or persistent
memory fidelity. See the [Nexus research order](NEXUS_V2.md).

## Design

Nine fits: three existing COG proposer checkpoints crossed with
true-label loss, true labels plus a MiniLM teacher, and true labels
plus deliberately mispaired MiniLM scores. The teacher saw exactly the
student's predicted COG spans, not its own entity proposals. I verified
the complete predicted span lists match across batching on all 614
training articles for all three seeds. The teacher processed training
articles only. The student dev split selected model and threshold;
the 100 official DWIE articles are the already-examined benchmark
from the [previous comparison](../cog-dwie-pretrained-001/REPORT.md).
They do not provide independent qualification for this new objective.

All three arms use {next(iter(heads)):,} trainable residual parameters,
identical frozen backbones, identical pair sampling and a four-epoch
budget. True-label and teacher losses are written in [the protocol](PROTOCOL.md).
There are no teacher features, supplied spans or evidence locations in
deployment. The mispairing is a within-update one-row roll, preserving
the marginal targets but not fully removing correlations among nearby pairs.

## Results

| Objective | Triple F1 | Precision | Recall | Cross-sentence recall |
| --- | ---: | ---: | ---: | ---: |
{table}

Teacher minus true labels: **{pp(d['F1']['delta'])} F1 points** (95%
paired document-bootstrap interval **{ci(d['F1'])}**) and
**{pp(d['cross_sentence_recall']['delta'])} cross-sentence recall points**
(interval **{ci(d['cross_sentence_recall'])}**). Intervals hold the
three seeds fixed. Teacher minus deliberately mispaired teacher:
**{pp(s['F1']['delta'])} F1 points** (interval **{ci(s['F1'])}**).
The promotion gate was at least +1 cross-sentence recall point with
a positive interval lower bound and no more than 1 F1 point lost
versus true labels. It {'passed' if x['registered_gate_passed'] else 'did not pass'}.

## Deployed cost

By construction, {same}. In a single-thread, batch-one profile with
seed 107, p50 for the longest band ({v['tokens'][0]}–{v['tokens'][1]}
tokens) was **{v['profiles']['gold']['p50_ms']:.2f} ms** with true
labels and **{v['profiles']['distill']['p50_ms']:.2f} ms** with teacher
training. Timings include input hashing, entity proposals, relation
scoring and output materialization, not teacher execution or evaluation.
These observations are not evidence of better matched-quality speed.

## What follows

Do not add the teacher to inference to repair this result. The next
architecture question is which relation information the compact
representation actually preserves, not simply whether it is diverse.
Test coding efficiency and decision fidelity separately; if a teacher
cannot make the evidence available to the frozen scorer, a narrowly
measured learned event read may be preferable to more context by default.
The [next protocol](NEXT.md) distinguishes that memory question from
actual text coding. Persistent writes remain unqualified.

[Replay instructions](REPLAY.md). The private handoff retains the nine
trained heads, per-article prediction IDs and logs without retaining
news text or teacher-state arrays.
"""
    Path('REPORT.md').write_text(doc)
if __name__=='__main__':main()
