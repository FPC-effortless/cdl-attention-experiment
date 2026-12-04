# COG-BIND-022 — inference-only causal diagnostic on original trained COG-021

**4 December 2026. NO NEW TRAINING, NO ORIGINAL TEST ACCESS, NO ARCHITECTURE PROMOTION.**

## Question

Does the frozen 021 COG improve if its query is prevented from writing to memory, if source record addresses are made independent of values, or if both operations are changed?

These interventions were declared as causal diagnostics, **not** matched retrained ablations. The original model was trained with the original operations; modifications at inference can cause representational mismatch.

## Verified original-source and checkpoint custody

- Immutable COG-021 source revision: `30c78e181d5de60c13d2c7fa3d92ef2beab8993a`.
- All 27 public ZIP parts verified against size and SHA-256; full archive SHA-256: `ad322ec2abc9d01f08f5a1153456684406bfaf622d659b93e12beb02f53396d1`.
- ZIP CRC, 214/214 member names, member sizes and SHA-256 all checked. Original **terminal COG, 100% contributor-supervision checkpoints** identified once per seed and safely loaded with `torch.load(weights_only=True)`.
- Three seeds: 10007, 10009, 10037; packed typed source keys/values and the unchanged 021 token-query interface; original weights loaded into all four arms with strict state-dictionary correspondence.
- Evaluation: `dev` only; 128 families per seed at each 8- and 16-record condition. Each family must answer both ordered values correctly in all five views (base, reversal, selected edit, unrelated edit and permutation). Family seeds are in the distinct 021 DEV namespace. This DEV panel is **not a fresh blinded external TEST**.
- Workflow: [GitHub Actions #47405345871](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/47405345871), job `nofit-diagnostic` **PASS**. Machine-readable DEV results are attached as the workflow artifact `cog-bind-022-frozen-inference-dev-diagnostic`.

## Strict complete families (out of 128 per seed)

| Intervention | 8-rec seed10007 | seed10009 | seed10037 | Total 8-rec /384 | 16-rec seed10007 | seed10009 | seed10037 | Total 16-rec /384 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact original 021 COG | 110 | 109 | 110 | **329 (85.68%)** | 58 | 61 | 65 | **184 (47.92%)** |
| Disable automatic query write | 105 | 107 | 111 | 323 (84.11%) | 55 | 59 | 60 | 174 (45.31%) |
| Source-key-only record address | 106 | 108 | 111 | 325 (84.64%) | 54 | 55 | 66 | 175 (45.57%) |
| Both interventions | 104 | 107 | 105 | 316 (82.29%) | 50 | 51 | 58 | 159 (41.41%) |

**Differences in total strict families versus the unchanged frozen model:**
- No query write: −6/384 at 8 records; −10/384 at 16.
- Source-key-only address: −4/384 at 8; −9/384 at 16.
- Both: −13/384 at 8; −25/384 at 16.

No paired family-level uncertainty interval is claimed here; the panel reports complete-family totals only and the intervention arms share the same source checkpoint.

## Scientific interpretation

The two simple inference-time interventions **did not rescue** the original trained model. Neither single intervention outperformed the unchanged baseline in aggregate; the combined change reduced its strict results even more. These results **do not establish** that automatic query writes or value-dependent source addresses are the main failure causes. They also **do not refute** their potential utility when the model is retrained for the changed mechanism.

The rank/context dependence across 8 and 16 records remains important. The next discriminating test should prioritize independent learned role–entity composition and direct value recovery. The four 021 memory operations are now source-faithfully ablatable, and the independent role-local/readout 2×2 controls have been implemented in `factorial021.py`.

## Open scientific and operational gates

1. Run matched **retrained** single-factor controls at identical data, parameter, optimizer, duration, seed, and supervision budgets, alongside competent narrow attention.
2. Evaluate strict counterfactual complete families with truly fresh qualified TEST; never tune against the known 021 result tables.
3. Measure whole-request GPU latency and retained/backing state on a real accelerator with matched optimized implementations.
4. Provide independent source/data review, artifact custody, compute admission and external replication before promotion.

**Disposition:** `NEGATIVE_FROZEN_INTERVENTION_DIAGNOSTIC`. No new trained improvement, model deployment or architecture promotion.


## Verified address-support versus value-answer discrepancy

The full [machine-readable GitHub Actions DEV artifact](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/47405345871) was downloaded and its internal JSON inspected after the workflow completed. On **all three seeds and both 8- and 16-record base DEV panels**, original trained COG showed **128/128 correct ordered contributor support pairs per seed**: **384/384** at both loads. This is a transient native-address support score measured from the original prefix activations, not a guarantee that the selected memory payload survived state updates.

Actual exact ordered value answers on the **same base families** were:
- 8 records: seed10007 121/128, seed10009 121/128, seed10037 121/128 = **363/384 (94.53%)**, despite 384/384 correct support pairs.
- 16 records: seed10007 82/128, seed10009 91/128, seed10037 98/128 = **271/384 (70.57%)**, despite 384/384 correct support pairs.
- Requiring **all five counterfactual views** to be correct further reduces strict accuracy to 329/384 (85.68%) at 8 and 184/384 (47.92%) at 16.

These observations prioritize **value fidelity, memory interference and downstream readout** over improving only the base contributor-position probe. The result does not alone tell whether the memory has lost the payload, the decoder ignores it, or their mapping is poorly learned. The separate frozen message-zero/swap diagnostic `diagnose_readout021.py` targets precisely that distinction.


## Second frozen experiment: retrieved-message causality

[GitHub Actions #47405895785](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/47405895785) **PASS**; exact original 27-part archive and three 100%-label-trained checkpoints independently loaded again, with no training or TEST access. The machine-readable artifact contains `frozen021_dev_diagnostics.json` and `frozen021_readout_dev.json`; it was downloaded and analyzed after the workflow.

The new `diagnose_readout021.py` changes **only** the original 021 decoder's two retrieved 8-dimensional value messages, after the original query-state update and read-address computation. In `zero_messages`, the two messages become zero. In `swap_messages`, they exchange roles. All original weights, read-address scores, prefix state, recurrent state, output heads, and the data/view definitions remain untouched.

Across three seeds (384 base DEV families per record load):

| Intervention | 8-record base both-value exact | 16-record base both-value exact | Both-support correct |
|---|---:|---:|---:|
| Original | **363/384** | **271/384** | 384/384 at both loads |
| Zero the two messages | 10/384 | 4/384 | 384/384 at both loads |
| Swap the two messages | 0/384 | 1/384 | 384/384 at both loads |

For the stricter requirement of five correct counterfactual views, both zero and swap interventions score 0/384 at both loads. This **does not** mean all individual answers were wrong: for example, zeroing messages yields 142/768 correct individual base answers at 8 records and 107/768 at 16 records. The reported base-pair figures avoid that ambiguity.

**Interpretation:** The original trained decoder uses the retrieved messages and their ordering. It is not merely outputting answers while ignoring memory. The remaining errors may arise from distortion/interference of the payload within the compressed matrix, from learned value decoding, or both. Perfect native support-position diagnostics do not identify which. The next decisive analysis should compare *actual retrieved value vectors* against the source-record write payloads, stratified by correct/wrong ordered answers; only after that should source-faithful trained ablations and an alternative memory encoding be promoted to GPU qualification.

**Status:** `FROZEN_MESSAGE_PATH_USES_MEMORY_CONFIRMED`. This is a causal evidence finding about the **existing fitted model**, not proof that the untrained 022 architecture fixes its mistakes or beats attention.
