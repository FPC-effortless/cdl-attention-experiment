# COG research handoff | December 5, 2026

This continuity snapshot preserves the recent synthetic independent-unit,
memory fidelity and semantic pilots. It does not change the main model.
The wider historical work remains in the [joint results index](https://github.com/FPC-effortless/cdl-attention-experiment/blob/85ff5e86b179dc1d0e228c0ee5e74d7eee0b63dd/research/nanocog-001/RESULTS_INDEX.md),
[COG-021](https://github.com/FPC-effortless/cdl-attention-experiment/pull/161),
[BIND-022](https://github.com/FPC-effortless/cdl-attention-experiment/pull/162)
and the [Veritas ledger](https://github.com/FPC-effortless/veritas/issues/482).
The archive does not imply those sources are exhaustive.

## Start here
- [COG-UNIT-001](unit-001/RESULTS.md): Dense local relay passed; hard selection lagged.
- [COG-UNIT-002](unit-002/RESULTS.md): Held-out tags passed only narrowly; near-collisions failed.
- [COG-UNIT-003](unit-003/RESULTS.md): Shared scoring rescued clean tags; eager fallback was slower.
- [COG-UNIT-004](unit-004/RESULTS.md): Raw language routing failed; exact routes rescued the relay.
- [COG-FIDELITY-001](fidelity-001/RESULTS.md): Fixed sharding rejected; exact-address overwrite passed typed inputs.
- [COG-FIDELITY-002](fidelity-002/RESULTS.md): Exact token match plus learned roles passed familiar forms; new wording failed.
- [COG-FIDELITY-003](fidelity-003/RESULTS.md): Diverse training passed a held-out combination; veto separated conflict and agreement.
- [COG-SEMANTIC-001](semantic-001/RESULTS.md): All four arms hit the directional fixture ceiling; local factorized fastest.

## Reproduce a pilot

Each experiment folder contains its protocol, results, and Python files.
Use an isolated Python environment with PyTorch and NumPy. From the
experiment directory, run its entry file to reproduce the CPU preflight,
or invoke its CUDA entry point as shown below. Archived GPU runs used
PyTorch 2.11.0+cu130 on RTX PRO 6000 unless a report specifies otherwise.
Timing is device-, version-, and implementation-dependent. All listed
experiments use synthetic generators. Do not supply gold routes to the
learned inference path. Do not score engineering-only controls as trained
results.

| Experiments | Entry module |
|---|---|
| UNIT-001/002/004 | qualify |
| UNIT-003 | fallback |
| FIDELITY-001 | fidelity |
| FIDELITY-002 | ground |
| FIDELITY-003 | wording |
| SEMANTIC-001 | semantic |

Example (replace semantic with the module for your directory):
```bash
python semantic.py
python -c 'import json,semantic; r=semantic.run(); open("fresh-results.json","w").write(json.dumps(r,indent=2))'
```

State boundaries: no credentials, private datasets, checkpoint bytes or
account URLs. GPU summaries are transcriptions when full machine output
was not exported. A receipt hash is not a recovered raw JSON or a checkpoint.
The CPU preflight is not scientific replication. Files can be verified
using `sha256sum -c SHA256SUMS` from the handoff root.

## What to try next
Keep the independent-unit lane separate. For COG-CORE, keep exact key
matching and single-field overwrite fixed. Use competing plausible events
and held-out whole language frames to distinguish template learning from
role and event grounding. Compare the local factorized encoder and an
attention control; test collateral damage separately from abstention.
Do not scale or commit silicon on ceiling results from a short synthetic
grammar. Veritas remains external to the architecture.
