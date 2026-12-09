# COG-SURROGATE-001 — reconstructed study

This is a freshly rebuilt and validated retrospective analysis. The earlier unpublished local package was lost; see [RECONSTRUCTION.md](RECONSTRUCTION.md). Original experimental source bytes were recovered from pinned GitHub identities, while analysis code, tests and output hashes are new.

**Finding:** fixed ridge regression reduces language-selection regret on three-seed configuration means, but loses against random on one archived seed. None of the twelve primary COG configurations passes the required paired-memory and revision conditions. A separate 60-second timing pilot can be screened by prefix loss without a learned surrogate. These observations establish neither adequate training nor prospective savings.

Read [REPORT.md](REPORT.md) for the assessment, [PROTOCOL.md](PROTOCOL.md) for fixed methods, and [REVIEW.md](REVIEW.md) for internal review. The [figure](evidence/results_overview.png) and [summary CSV](evidence/selection_summary.csv) use the computed results. [reconstruction_comparison.json](evidence/reconstruction_comparison.json) compares new results with explicitly transcribed earlier summaries; matching numbers are not recovery of the old commit.

## Reproduce offline without replacing delivered evidence

Run from this directory with Python 3.12 and the dependencies in `requirements-analysis.txt`:

```bash
sha256sum --check SHA256SUMS
mkdir -p reproduction
python build_dataset.py --out reproduction
python selector.py --input reproduction/normalized.json --output reproduction/selector_results.json
python continuation.py sources/walsh002/gpu_equal_time.json > reproduction/continuation_results.json
python adjudicate.py --data reproduction/normalized.json --selection evidence/selector_results.json --out reproduction/adjudication.json
python plot_results.py --selector reproduction/selector_results.json --continuation reproduction/continuation_results.json --output-dir reproduction
python compare_reconstruction.py --evidence reproduction
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q test_build_dataset.py test_selector.py test_continuation.py test_adjudicate.py
```

The adjudicator deliberately uses the authenticated delivered selector receipt, preserving its frozen choices. Fresh predictions go to `reproduction/` for comparison. A divergent receipt requires investigation; do not automatically overwrite delivered evidence or repin its digest. Numerical-library or rendering changes can affect final digits or image bytes without changing the scientific question.

Production commands authenticate the specific recovered source cohort. Generic helpers accept synthetic test fixtures, but do not authorize arbitrary new research datasets. No archived training code or model weights are executed.

## Package map

| File | Purpose |
|---|---|
| `build_dataset.py` | Byte authentication and allowlisted development extraction |
| `selector.py` | Grouped, fixed pre-run selection with all predictions and outcomes retained |
| `adjudicate.py` | Per-seed qualification and unchanged-choice seed sensitivity |
| `continuation.py` | Separate fixed prefix-loss diagnostic with exact random comparison |
| `compare_reconstruction.py` | Post-analysis comparison with earlier reported numerical summaries |
| `sources/` | Original small source, protocol and measurement files; no weights or corpus records |
| `evidence/` | New analysis outputs, figure, CSV and executed validation receipt |
| `prior_reported_results.json` | Explicit conversation transcription, not an original machine receipt |
| `SHA256SUMS` | Manifest of delivered file bytes, excluding itself |

The primary sample is twelve related configurations with three seeds each; 220 overlapping pools are not independent. The 1,024-update screening budget and separate 60-second pilot do not establish convergence. Three required competence targets are constant zero, and the separate matched-exposure pilot remains incomplete. Keep these boundaries when using the results.
