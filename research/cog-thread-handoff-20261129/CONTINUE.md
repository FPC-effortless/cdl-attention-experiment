# Continuation instructions

## Recover source

```bash
git clone --branch research/cog-kaggle-040 https://github.com/FPC-effortless/cdl-attention-experiment.git
cd cdl-attention-experiment
cat AGENTS.md
cat COG_THREAD_HANDOFF.md
```

Prefer a new isolated branch for new research. Keep existing reference checkpoints immutable. `workspace-text-snapshot.zip` is historical recovery material; do not silently replace canonical scripts with it.

## Kaggle campaign

- Notebook: https://www.kaggle.com/code/eweewee2/cog-retrieval-scale-040
- Private inputs: https://www.kaggle.com/datasets/eweewee2/cog-retrieval-scale-040-inputs
- Source: `research/cog-kaggle-040/{run.py,run.ipynb,train.py,architecture.py,manifest.json}`.
- Six models: HH/COG and GQA for seeds 9503, 9517, 9533. Continue original nine-pass checkpoints through pass 18.
- Learning rate 0.0005, batch 128, FP32, gradient norm clipping 1, original AdamW moments; COG address 24, payload 32. See actual code for all authoritative details.
- Runtime checks verify 18 input hashes and CPU/GPU agreement before training. Each session schedules two jobs concurrently on two T4 GPUs. Each completed epoch writes a checkpoint.
- Authenticate with the owner's separately stored `kaggle.json`, mode 0600, by setting `KAGGLE_CONFIG_DIR` to its containing directory. Never print or commit its contents.

```bash
kaggle kernels status eweewee2/cog-retrieval-scale-040/3
kaggle kernels status eweewee2/cog-retrieval-scale-040/4
kaggle kernels logs --follow eweewee2/cog-retrieval-scale-040/3
# After the chosen version completes:
kaggle kernels output eweewee2/cog-retrieval-scale-040/3 -p cog040-output
```

Confirm the installed CLI honors version selection. Preserve the selected version explicitly. The retained logs show different epoch timings for v3 and v4 but matching deterministic first-pass counts. Do not pool duplicates as six additional seeds.

## On completion

1. Download every final checkpoint, result JSON and raw prediction array. Verify the six intended (architecture, seed) pairs and pass 18, and record SHA-256 hashes.
2. Recompute paired, per-query, all-eight/strict and absent-value metrics from saved predictions with the canonical evaluation definitions. Keep audit and fresh panels separate.
3. Report all seeds and failed qualification, if any. GQA qualification is at least 90% paired accuracy in each seed, not simply a mean above 90%.
4. Compare equal exposure to COG-039 small models, and compare parameter/state budgets explicitly. Do not call nine-pass vs eighteen-pass results equal budget.
5. Archive outputs to Library and add exact recoverable identities and the verified report to GitHub. Update this entry point, leaving prior reports immutable.

## Scientific work after the GPU comparison

Keep the symbolic retrieval and byte-revision tracks distinct. On the latter, full-vocabulary other-owner errors remain substantial. COG-039 owner-key intervention improved 8,560 to 9,190/11,520 but broke 447 previously correct answers; the learned alignment trade-off remains unresolved. COG-038 payload expansion did not establish a byte-level fix. Evaluate causal write/read/context interventions in the actual new model and task rather than assuming earlier interventions transfer.

For new sweeps, predeclare split families, seed repetitions, controls and promotion criteria. Keep a fresh final panel unavailable for candidate selection. Cluster uncertainty by world/family and distinguish conditional intervals over fixed seeds from evidence about new initialization seeds.

## Limits

This preservation pass does not rerun historical training or forward passes. Supplied analyses in the thread contain hypotheses and some overstatements; read `RESEARCH_RECORD.md` before using them as claims. The handoff preserves known artifacts and source rather than manufacturing missing logs or a raw chat transcript.
