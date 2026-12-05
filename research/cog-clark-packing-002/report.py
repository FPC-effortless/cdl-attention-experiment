"""Verify paired audit rows, then render a decision-focused report."""
import json
from pathlib import Path
p=Path('evidence'); m=json.loads((p/'RESULTS.json').read_text()); R=m['results']; base=None
rows=[]
for a,v in R.items():
    raw=[json.loads(x) for x in (p/f'rows-{a}.jsonl').read_text().splitlines()]
    keys=[(x['q'],x['cut'],x['article'],x['kind'],x['before']) for x in raw]
    if base is None:base=keys
    assert keys==base and len(raw)==1518
    ix=[i for i,x in enumerate(raw) if x['kind']=='changed' and x['before'] is not None]
    assert len(ix)==492
    both=lambda k:sum(raw[i][k] and raw[raw[i]['before']][k] for i in ix)
    assert both('literal')==v['pair_literal'] and both('exact')==v['metrics']['changed']['both']
    c=v['metrics']['changed']; s=v['metrics']['stable']; delta=v['paired_vs_overlap']['changed']; interval=delta['ci95']
    rows.append(f"| {a} | {v['pair_literal']} | {c['both']} | {c['em']} | {s['em']} | {c['stale']} | {v['avg_reader_tokens']:.1f} |")
    if a=='overlap':
        assert c['both']==7 and c['em']==50 and s['em']==55, 'baseline did not reproduce prior reader'
top=max(R,key=lambda a:R[a]['metrics']['changed']['both'])
if (top!='overlap' and R[top]['paired_vs_overlap']['changed']['ci95'][0]>0
    and R[top]['metrics']['stable']['em']>=R['overlap']['metrics']['stable']['em']
    and R[top]['metrics']['changed']['stale']<=R['overlap']['metrics']['changed']['stale']):
    decision=f"{top} improves complete pairs in this fixed-reader comparison. Keep it as the challenger for an independent news test. It does not qualify persistent writes."
else:
    decision="Keep the original overlap window as the control. The tested passage changes did not demonstrate a robust gain in complete before/after answers. Do not promote a passage policy or enable persistent writes from this run."
ci='\n'.join(f"- {a}: **{v['paired_vs_overlap']['changed']['gain']}** gains, **{v['paired_vs_overlap']['changed']['loss']}** losses, descriptive 95% paired question-cluster interval **[{100*v['paired_vs_overlap']['changed']['ci95'][0]:+.2f}, {100*v['paired_vs_overlap']['changed']['ci95'][1]:+.2f}] pp**."
            for a,v in R.items() if a!='overlap')
stable='\n'.join(f"- {a}: recovered **{v['paired_vs_overlap']['stable']['gain']}** previously missed stable answers; lost **{v['paired_vs_overlap']['stable']['loss']}** that overlap got right."
                 for a,v in R.items() if a!='overlap')
out=f"""# COG-CLARK-PACKING-002: Passage selection with one frozen question-answer reader

**Decision:** {decision}

[CLARK-News](https://aclanthology.org/2025.findings-naacl.168/) provides dated published articles and Wikidata-derived questions. This replay uses the same 1,518 mapped snapshots and 492 paired changes as [reader qualification](https://github.com/FPC-effortless/cdl-attention-experiment/blob/3925e84790bec2b30073a1e3a6947ab82e0fe04c/research/cog-clark-reader-001/REPORT.md). The questions are templated, not independently authored; no synthetic article or test fixture is counted as evidence.

The top-ranked eligible article, reader weights, and one reader call per snapshot are fixed. The three policies spend approximately the same source-token budget (192 combined COG-token positions, allowing up to four positions of decoded-piece retokenization drift). The reader uses its own tokenizer, so exact effective input lengths are recorded separately. Policies are: baseline contiguous overlap; rare query terms plus sentence co-occurrence, contiguous; and two non-overlapping rare-term excerpts in source order, with cross-gap answers disallowed. Ranking and window selection do not use provided answers or evidence links. IDF only sees articles eligible at the snapshot date. No learned weights were updated.

| Passage strategy | Both canonical strings visible / 492 | Both answers correct / 492 | New answer correct / 492 | Stable answer correct / 529 | Stale answer after change / 492 | Mean reader input tokens |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

All three use the same article; both annotated articles were selected in **{R['overlap']['both_annotated']}/492** transitions. Literal coverage is a normalized string diagnostic, not adjudication that text supports the answer. A split passage can contain the individual string fragments without allowing an answer that crosses the gap; the scorer also treats a source’s first spaced ellipsis as a conservative span boundary. Exact matching does not grade aliases. The stable slice checks ordinary accuracy when truth stays the same, not cross-session memory isolation.

Changes versus original overlap at the question level:
{ci}

Stable answers versus overlap:
{stable}

The original top-article baseline replayed at **7/492** complete pairs, **50/492** new answers, and **55/529** stable answers. There were **{m['unique_passages_scored']}** distinct question–passage inputs evaluated by the same public QA-trained MiniLM reference. These are not measurements of a COG neural backbone or a write policy; no latency claim is made. Reported intervals are conditional on this corpus and checkpoint; they are not independent replication. Extend with a stronger grounded reader and a held-out real timeline set, before introducing memory writes or comparing deployed hardware.

[Reproduction](REPLAY.md)
"""
Path('REPORT.md').write_text(out)
