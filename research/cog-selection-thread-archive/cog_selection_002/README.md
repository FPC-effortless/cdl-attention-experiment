# COG-SELECTION-002

Offline experiment selection, complete resource accounting, and prospective qualification for COG research.

**Status:** tested retrospective analysis and a proposed prospective protocol. No model training, model-weight execution, protected TEST access, external publication, merging or deployment occurs in this package. Actual training savings are unmeasured. Historical evidence is preserved byte for byte.

## Read first

- [REPORT.md](REPORT.md): findings, recommendation, resource reconciliation and scaling implications.
- [docs/PROSPECTIVE_PROTOCOL.md](docs/PROSPECTIVE_PROTOCOL.md): adequate-training requirements, shadow/live qualification, objectives and acceptance gates.
- [docs/EVIDENCE_AUDIT.md](docs/EVIDENCE_AUDIT.md): independent source and scientific scope audit.
- [docs/REVIEW.md](docs/REVIEW.md): independent implementation review and corrected issues.
- [figures/COG_Selection_Tradeoffs.png](figures/COG_Selection_Tradeoffs.png): cross-objective selection tradeoffs.
- [validation/validation.json](validation/validation.json): executed tests and byte-identical reproduction receipts.

## Reproduce

Python 3.12.16, NumPy 2.3.5 and Matplotlib 3.10.8 were available in the execution environment. NumPy is needed for the offline ridge calculation; Matplotlib is needed only for plotting. No PyTorch, CUDA, model checkpoint, training dataset download or external endpoint is required.

From the extracted package directory, in an environment with those dependencies:

```bash
python -m unittest discover -s tests -v
python run.py --out fresh-results
```

The output directory must not exist. The runner refuses to write into historical sources or overwrite prior output. Run a second time with a different directory and compare `scientific_output_hashes.json`. Timing receipts are intentionally separate from deterministic scientific outputs. The delivered first run was 1.191 seconds wall and 1.189 process-CPU seconds, excluding recovery, tests, plotting, packaging and development work.

The baseline input is the exact COG-SURROGATE-001 source at commit `58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0`; `SOURCE_MANIFEST.json` records Git blob and SHA256 digests. The inherited report is internally dated 9 December; this extension was performed 10 December 2026. This is a new analysis package, not a claim of the original implementation's identity.

## Package map

| Path | Purpose |
|---|---|
| `cogselect/evidence.py` | Exact-byte admission, pinned scientific validation, approved split boundaries |
| `cogselect/static.py` | Ridge/random/diverse static selection; grouped, seed and temporal holdouts |
| `cogselect/policies.py` | Immutable prefix views; prefix, diversity, reserved-family and fixed-shape extrapolation rules |
| `cogselect/continuation.py` | Separate Walsh replay, 14 policy variants, exact random enumeration |
| `cogselect/accounting.py` | Recorded cumulative costs, complete-cost unknowns, bill schema and scaling scenarios |
| `cogselect/stress.py` | Synthetic delayed-memory counterexamples, kept separate from historical results |
| `run.py` | Offline driver, fresh outputs, scientific hashes and local execution receipt |
| `tests/` | 76 executed scientific, boundary, custody and accounting checks |
| `sources/` | Ten authenticated historical reference files; no model weights |
| `results/` | Full decisions/adjudication, CSV summaries, ledger, scenarios and unknown-cost template |
| `validation/` | Test output and independent-directory reproduction manifest |

The pure helper APIs support synthetic fixtures for tests. They are not a qualified scheduler or a license to extrapolate the one-million-parameter ridge model to 100M–2B. The production driver admits only pinned historical data. New policy tie-breaking is alphabetic; original continuation tie-breaking used a fixed arm order. All actual archived prefix losses are distinct, so no reproduced choice changes.

## Evidence limitations

SEARCH-002 has twelve related configurations, each with three seeds; the 220 candidate pools overlap. Walsh contains five heterogeneous arms with three seeds at a 60-second endpoint. Do not pool their losses or budgets. SEARCH has no complete multi-candidate learning-curve panel; Walsh has no cognitive outcomes or adequately trained endpoint. All primary SEARCH paired/revision metrics are zero. Synthetic examples demonstrate failure mechanisms, not empirical frequencies.

Resource replay includes actual step overshoots and all paid prefixes. Missing FLOPs, energy, acquisition costs, provider occupancy, failed historical attempts and external persistence remain unknown. Conditional local-cost intervals are not bounds on future complete cost. Random-before-training and random-after-prefix are separate comparators. All 14 Walsh policies are new retrospective analyses, not prospective qualification.
