# Reproducing the archived offline studies

Use a fresh clone or extraction. Preserve the study directories intact. The original reports record Python 3.12.16, NumPy 2.3.5 and Matplotlib 3.10.8; Python 3.10+ is the minimum documented for SHADOW-002/003/004. The production SHADOW code uses the standard library; SELECTION requires NumPy, and one SHADOW-003 test requires NumPy. Matplotlib is optional and used only for the SELECTION figure.

The runners import the standard-library `resource` module and label peak RSS using Linux KiB semantics. Use Linux for the recorded resource interpretation; Windows compatibility is not established. Scientific replay does not need PyTorch, CUDA, model checkpoints, a model training dataset download or a paid endpoint.

## Verify custody before execution

Check the archival publication manifest and SHA-256 inventory. Keep original ZIPs unchanged. If extracting, reject paths that escape the intended extraction directory. Do not edit pinned source copies to make a failed hash check pass. Record a new correction separately.

Absolute `/workspace/...` paths appearing inside source manifests are historical provenance, not required installation locations. The inspected production runners resolve their actual inputs relative to their own study directory. Vendored modules must retain exact bytes because receipts bind implementation hashes.

## Run one study at a time

Execute each block from that named study's directory. Choose a new output path for each run; the runners deliberately reject existing destinations. The commands below do not launch neural training.

### COG-SELECTION-002

From `cog_selection_002/`, with NumPy installed:

```bash
python -m unittest discover -s tests -v
python run.py --out /tmp/cog_selection_002_reproduction_new
```

Required relative inputs: `SOURCE_MANIFEST.json`, `sources/cog-surrogate-001/`, and the `cogselect/` package. The runner verifies historical bytes before and after analysis. It emits ten scientific files plus their hash inventory; timing/platform receipts are deliberately nondeterministic and should not be compared byte for byte. Compare the scientific-output hashes using the pinned dependency environment.

The original implementation ZIP contains the original prospective protocol. The subsequently adopted policy notice is preserved separately in SHADOW-001. Keep both versions; use the adopted priority-only decision for current operating authority.

### COG-SHADOW-001

This round is a policy/configuration record, not an executable model study. Inspect `COG_Shadow_001_Config.json`, `COG_Shadow_001_Decision.md` and `VALIDATION.json`. The latter binds both original and revised protocol identities.

### COG-SHADOW-002

From `cog_shadow_002/`:

```bash
python -m unittest discover -s . -p test_shadow.py -v
python run_demo.py /tmp/cog_shadow_002_reproduction_new
```

The demo uses `fixtures.py` and `shadow.py`. The `campaign_sources/` directory documents the separate historical readiness assessment; it is not a model-training dependency. The demo's thresholds, exposures, timestamps and endpoints are expressly fictional.

### COG-SHADOW-003

From `cog_shadow_003/`, with NumPy available for the independent equation test, the following two commands use the public normalized fixture and synthetic tests:

```bash
python -m unittest discover -s . -p 'test_*.py' -v
python selector_outputs/reproduce.py /tmp/cog_shadow_003_selector_new
```

The complete preserved preparation run additionally requires authorized access to the private context archive:

```bash
python run_preparation.py /tmp/cog_shadow_003_preparation_new
```

Required relative inputs for the complete preparation include `vendor/shadow_v1.py`, `selector_fixtures/normalized.json`, `current_evidence/SOURCE_MANIFEST.json` and every file it enumerates, `numerical_outputs/current_handoff.json`, `numerical_outputs/original_failure_summary.json`, and `selector_outputs/executed/structure003_declared_architectures_inputs.json`. The preparation runner intentionally authenticates these preserved context inputs; a public subset that omits private evidence cannot claim to reproduce that complete preparation run. The 136-test suite uses synthetic current-status/numerical fixtures and does not load those private snapshots.

`selector_outputs/reproduce.py` explicitly adds its study root to the import path. The other scripts use same-directory imports; run the commands from the indicated study directory. Retain the exact vendor and selector bytes or expect implementation identity checks to change.

### COG-SHADOW-004

From `cog_shadow_004/`:

```bash
python -m unittest discover -s . -p 'test_*.py' -v
python run_comparison.py /tmp/cog_shadow_004_reproduction_new
```

Required relative inputs: `vendor/selector003.py` and the complete `historical_inputs/` directory. All five historical/reference files are checked against `historical_inputs/SOURCE_MANIFEST.json`. No live sibling study installation is required: this package includes its authenticated prior selector and admitted input copies.

The accepted delivered replay is `validation/final_comparison/`. Earlier development output under `validation/executed_comparison/` was superseded before final delivery and excluded from the canonical implementation ZIP. Do not mix its pre-correction source hashes with final validation. If retained for development custody, label it explicitly as superseded.

The four-prefix rule abstains on the real Walsh archive; its functional execution is demonstrated on clearly labeled synthetic data. Endpoint journal hashes and local times may differ on rerun. Compare the supported policy results and declared invariants, not every timestamp byte.

## Report reproduction honestly

Record the checkout commit, interpreter/dependency versions, command, exit code, test counts, output hashes and known resource scope. Distinguish new reproduction from the originally delivered run. A successful offline replay does not refresh old campaign status, independently attest input truth, create a pre-training commitment, establish scientific adequacy or measure savings.
