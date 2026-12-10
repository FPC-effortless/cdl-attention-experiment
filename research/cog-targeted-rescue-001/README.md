# COG targeted rescue study

Checkpoint-backed follow-up to MATCHED-OUTCOMES-176. This directory contains an exploratory diagnostic, not a newly trained model or an architecture qualification.

`PROTOCOL.md` fixes the primary sample and interventions. `DECODING_SUPPLEMENT.md` documents the adaptive final-read test separately. `run.py` restores terminal weights strictly and intervenes on memory components or sparse routing labels. `audit.py` reproduces historical aggregates and measures ambiguity in the five-byte routing interface. `summarize.py` creates aggregate-only results. Original private archives, evaluation rows and corpus text are excluded from public publication.

`reference.py` offers one operational contextual-COG reference profile with compact carried state and checkpoint-bound snapshots. It wraps unchanged U_ctx terminal models; it does not combine all later COG variants or qualify this model for semantic use. It has no oracle controls. `test_reference.py` checks exact continuation, snapshot ownership and checkpoint mismatch rejection across three seeds. The measured CPU FP32 batch-one carried state is 3,488 bytes after compaction, versus 92,192 bytes retained through views in the historical implementation; weights and transient peaks are excluded. Snapshot restoration tests use a separately constructed model instance in the same process.

## Reproduction

Use an isolated checkout of source commit `c309d970e82ec2e18f14da0d0fd4649b909d049d` from `FPC-effortless/cdl-attention-experiment`, then copy this directory into that checkout's `research/` folder. This matters: source hashes in each checkpoint must match; do not substitute whichever model file happens to be on the current default branch. Python 3.12, NumPy, PyTorch CPU and safetensors are required. The recorded run used PyTorch 2.11.0+cpu; original evaluation used 2.10.0+cpu. See the evidence environment receipt for exact versions.

The private originals bundle contains all nine terminal training archives (including optimizer state) and nine original evaluation archives. Extract each nested ZIP into `inputs/<artifact-name>/`. The separately preserved original corpus ZIP must be extracted into `inputs/corpus/`. Its development subset is from the original TRAIN inventory; official validation/TEST are not used. A historical fallback folder `inputs/eval-U-9001/` is also accepted for the first evaluation.

Copy `SOURCE_ARTIFACTS.json` to the checkout root as `artifacts.json` for archive-level audit. Retain the original ZIPs under `inputs/<artifact-name>.zip`; the terminal loader independently verifies model/member/source hashes and evaluation receipt identity. Do not obtain weights from an unrelated same-named checkpoint.

```bash
python research/cog-targeted-rescue-001/test_interventions.py
python research/cog-targeted-rescue-001/audit.py inputs results
python research/cog-targeted-rescue-001/run.py --inputs inputs --out results --arm U --seed 9001 --n 4
```

Run the last command for each of U, U_ctx and A0 and each of 9001, 9011 and 9029. Then:

```bash
python research/cog-targeted-rescue-001/decode_probe.py
python research/cog-targeted-rescue-001/summarize.py results
```

The runner uses four CPU threads per process. `run_remaining.py` is optional local orchestration for seeds 9011 and 9029 only, after seed 9001 has completed. It starts no remote job and allocates no paid compute.

## Interpretation boundaries

- Correcting routes/payloads with labels is a privileged diagnostic, never inference-time model capability.
- Swapping an entire state is a replay consistency check. Component swaps may be off-manifold.
- The suffix-only address ceiling allows a separate optimal mapping for each trained seed and applies only at annotated write/query endpoints in this finite panel. It is not a ceiling on complete-model accuracy or on contextual COG.
- Exact byte argmax and complete pairs are distinct from changes in probabilities or raw history sensitivity.
- The first-four-per-cell primary sample contains 288 matched seed/episode groups across three architectures (864 model-pairs); it is retrospective development data, with only three independent training seeds.
- Gold final-read codebook vectors may be outside the states the decoder encountered in training. Failed gold insertion cannot prove that every possible reader or representation would fail.
- No new training, TEST evaluation, language-retention requalification, scaling claim, or architecture promotion is implied.
