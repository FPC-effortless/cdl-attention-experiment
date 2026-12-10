# COG-STRUCTURE-004 — numerical execution isolation

## Verified result and current scope

On December 10, 2026, **strict deterministic execution with the `aot_eager`
compiler backend passed all five original qualification arms on an RTX PRO 6000
Blackwell with PyTorch `2.11.0+cu130`: 48,876 comparison records, zero failures.**
These are numerical, optimizer, checkpoint, carried-state and decode comparisons;
they are not counts of trained models or evidence of language-model quality.
The public aggregate record is [BLACKWELL_NUMERICAL_RECEIPT.json](BLACKWELL_NUMERICAL_RECEIPT.json).

| Execution policy | Status |
|---|---|
| Strict deterministic execution plus whole-scan `aot_eager` | Verified five-arm Blackwell numerical pass: 48,876 comparisons, 0 failures |
| Compiled affine forward plus original eager backward and eager outer autograd | Rejected as a shared execution correction: four arms passed; rotation/gain 0.2 failed 75 assertions |
| Original Tesla T4 execution | Not requalified by these Blackwell results |
| Training throughput, adequately trained model quality, full training | Not established or performed by this study |

The architecture is frozen. The correction changes execution policy, with no
change to the model equations, custom derivative, AdamW recipe, initialization,
data, or original numerical tolerances. No RESTORE-005 checkpoint is loaded.
AOT-eager qualification establishes a working numerical route on the measured
hardware. It does not establish an Inductor speedup or performance parity.

## Frozen experimental contract

The four model/runtime/preflight dependencies remain byte-identical to the
original public source. The native model has **16,996,100 parameters**, fresh
all-H initialization and seed **9301**. It processes two consecutive windows
from each of the same four WikiText documents. AdamW state continues between
updates; the unchanged update function starts each window without an incoming
recurrent state. Separate original-gate checks exercise serialized carried
state, checkpoint restoration and decode continuation.

| Setting | Frozen value |
|---|---|
| Public corpus | Salesforce/WikiText, `wikitext-103-raw-v1`, official validation split |
| Dataset revision | `b08601e04326c79dfdd32d625aee71d232d685c3` |
| Validation parquet SHA-256 | `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c` |
| Reconstructed JSONL | 60 complete documents; 1,157,213 bytes |
| JSONL SHA-256 | `002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca` |
| Native initialization | Fresh all-H 17M, seed `9301` |
| Batch and context | 4 documents; 2,048 byte targets per update |
| Optimizer | AdamW, learning rate `1e-4`, betas `(0.9, 0.95)`, epsilon `1e-8`, weight decay `0.1` |
| Optimizer implementations | `foreach=False`, `fused=False` |
| Ordinary comparisons | `atol=1e-5`, `rtol=1e-3` |
| Actual parameter-delta comparisons | `atol=1e-7`, `rtol=5e-3` |
| Predictions | Exact argmax equality |
| Matmul policy | `torch.set_float32_matmul_precision("highest")` |
| Launch environment | `CUBLAS_WORKSPACE_CONFIG=:4096:8`; OMP and MKL threads `2` |
| Deterministic campaigns | `torch.use_deterministic_algorithms(True, warn_only=False)` before CUDA initialization |
| Compilation cache | Separate directory for each worker process |
| GPU campaign limit | 1,200 seconds; failures are recorded, with no CPU fallback |

The five unchanged qualification arms are native/gain 0, anisotropic/gain 0,
anisotropic/gain 0.2, rotation/gain 0, and rotation/gain 0.2. Each uses the
original `cog-structure-003/preflight.py` arguments and comparisons.

## Implementation and interpretation

### Native diagnostic and captured-input references

`native_isolation.py` compares two eager executions and an explicitly selected
compiled execution over both optimizer updates. It checks exact initial-state
alignment and eager repeatability, records actual scan and layer outputs, reports
prediction margins, and compares named gradients with actual AdamW deltas.

Instrumented updates are checked against uninstrumented updates from identical
incoming weights and optimizer moments. Captured-gradient optimizer replays
separate identical-gradient update execution from the effect of different
incoming gradients. At the second update, a swapped-gradient replay holds the
eager incoming weights and moments fixed; it does not explain the entire
history difference between two already diverged trajectories.

`scan_oracle.py` supplies an independent serial recurrence and a separately
implemented reverse-loop VJP. Real captured operands and both output cotangents
can be compared with eager/compiled custom backward, standard autograd,
FP32 serial, FP64 hierarchy and FP64 serial execution. Promoting captured FP32
operands to FP64 is a higher-precision scan reference, not a full-model FP64 run.

`tensor_capture.py` restores per-tensor shape, stride and storage offset and
rejects inconsistent overlapping values. It does not recreate cross-tensor
storage aliasing, allocation alignment or the upstream autograd graph. Captures
are from the first scan call in each update, not every scan in the model.

### Strict deterministic qualification

`deterministic_worker.py` applies strict determinism before CUDA or model
construction and verifies that Inductor inherited the deterministic setting.
`deterministic_campaign.py` runs the unchanged native diagnostic for default
Inductor, the precision-control variant and `aot_eager` in fresh processes.
Only an admitted candidate proceeds to the original five-arm gate. Admission
requires both update comparisons, exact eager repetition, exact optimizer
replays, exact instrumentation controls and aligned initialization.

The candidate priority is the precision-control variant, then `aot_eager`.
The verified five-arm result above used `aot_eager`. Strict determinism is a
combined execution intervention; this pass alone does not assign the original
discrepancy to one CUDA operation or one compiler transformation.

### Forward-only compilation candidate: rejected as a shared correction

The evaluated candidate is labeled
`affine_forward_no_contraction_eager_backward`. It compiles only the frozen
`runtime.affine` forward with:

```python
torch.compile(rt.affine, backend="inductor", fullgraph=True,
              options={"emulate_precision_casts": True})
```

`forward_only_policy.py` reuses the original forward, `scan_affine`,
`scalar_scan` and `paired_scan` **code objects**, substituting only the bindings
needed to reach the compiled affine forward. The backward is the **exact
original `ReverseScan.backward` callable**, including its decorator. Innovation
and coefficient calculations, output views and outer autograd remain eager.
No new derivative or architectural mechanism is introduced.

Construction checks verify those identities and unchanged original globals.
`forward_only_worker.py` loads the pinned source directory explicitly and
verifies the actual origins and hashes of eight project modules, including the
parent model. This works with `PYTHONSAFEPATH` enabled and prevents a same-named
file in an ambient working directory or `PYTHONPATH` from selecting the wrong
diagnostic. Conflicting preloaded project modules are rejected.

`forward_only_campaign.py` first runs fresh native isolation, then replays both
new captures against eager execution with exact comparisons. A captured absent
incoming state remains absent in the primary replay. A separately labeled,
equivalent explicit-zero-state control checks the incoming-state gradient.
Only a passing native diagnostic **and both passing exact capture replays**
can admit the candidate to all five original qualification arms.

The completed Blackwell experiment passed those admission controls: the native
diagnostic was exact across both updates, the two fresh capture replays passed
**48 of 48 exact comparisons**, and all **15 of 15 construction identity
checks** passed. The subsequent unchanged five-arm gate rejected the candidate:

| Qualification arm | Forward-only result |
|---|---|
| Native, gain 0 | Passed |
| Anisotropic, gain 0 | Passed |
| Anisotropic, gain 0.2 | Passed |
| Rotation, gain 0 | Passed |
| Rotation, gain 0.2 | Failed: 75 assertions |

For rotation/gain 0.2, the failures were **71 first-update parameter-delta
checks, 3 next-update parameter-delta checks and 1 first-prediction panel**.
That prediction panel contained **1 differing argmax out of 8,192**. The maximum
absolute first-update logit difference was `1.87754631e-6`; the maximum absolute
actual parameter-delta difference was `4.12389636e-6`. These are assertion
records over tensors or panels, not counts of individual scalar parameters.
All five workers completed without exceptions, so this is a numerical rejection.
The aggregate result is recorded in
[BLACKWELL_NUMERICAL_RECEIPT.json](BLACKWELL_NUMERICAL_RECEIPT.json).

Passing the native and captured first-scan controls did not establish parity
across the geometric arms. **Strict deterministic whole-scan `aot_eager`
remains the qualified shared execution policy on the measured Blackwell
environment.** The forward-only implementation is retained as a reproducible
failed execution candidate; its result does not establish an architectural or
derivative defect.

The compiler precision option affects more than one lowering detail. In
[PyTorch 2.11 Triton code generation](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_inductor/codegen/triton.py),
it also controls floating-point fusion. A passing control would not, by itself,
prove that fused multiply-add was the sole source of the original discrepancy.
See also the [PyTorch numerical-accuracy documentation](https://docs.pytorch.org/docs/2.11/notes/numerical_accuracy.html).

## Reproduction from public inputs

### 1. Obtain the pinned source

Use a checkout containing the corrected source-selection worker. For example:

```bash
git clone --filter=blob:none --no-checkout https://github.com/FPC-effortless/cdl-attention-experiment.git cog-structure-repro
cd cog-structure-repro
git sparse-checkout init --cone
git sparse-checkout set research/cog-structure-004 research/cog-structure-003 research/cog-structure-002 research/cog-structure-001 research/cog-lm-context-002-paired
git fetch origin 1e04d30f568392924c945b3da2646fa8a187c2b7
git checkout --detach 1e04d30f568392924c945b3da2646fa8a187c2b7
```

The frozen diagnostic implementation comes from
`1e97984a112f8136d1fb11c92b88c87816577b70`; the model and corpus-packing source
come from `21f6b21bd031d5aff58ab6c9a16724047d8a88a5`. The later worker commit
adds execution wrappers and source-selection checks without editing those
frozen dependencies.

Use Python 3.11 or newer. GPU qualification requires the already installed
PyTorch build `2.11.0+cu130` and an RTX PRO 6000 Blackwell. `pyarrow` is needed
only to read the public validation parquet. The launchers reject mismatched
hardware/software and do not install or replace Torch. All output directories
below must be new.

### 2. Reconstruct the exact validation fixture

This downloads only the pinned official validation parquet. It does not fetch
training or official test data, use a private checkpoint, or require a secret.
The public packing functions preserve article boundaries. The final hash is an
execution gate, so a different serialization or document selection cannot
silently substitute for the frozen fixture.

```bash
python - <<'PY'
import hashlib
import importlib.util
import json
from pathlib import Path
from urllib.request import urlopen

out = Path("/tmp/cog-structure004-public-inputs")
out.mkdir(exist_ok=False)
revision = "b08601e04326c79dfdd32d625aee71d232d685c3"
part = "validation-00000-of-00001.parquet"
url = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{revision}/wikitext-103-raw-v1/{part}"
with urlopen(url, timeout=60) as response:
    content = response.read()
assert hashlib.sha256(content).hexdigest() == "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
(out / part).write_bytes(content)

source = Path("research/cog-lm-context-002-paired/pack.py")
assert hashlib.sha256(source.read_bytes()).hexdigest() == "e712a59677d905e7983be2ab8117617292eaabb316df60b324a79d7f5d88d08e"
spec = importlib.util.spec_from_file_location("public_wikitext_pack", source)
pack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)
documents = list(pack.docs(pack.rows(out, pack.SPLITS["dev"])))
seen_titles, seen_texts = set(), set()
fixture = out / "dev.jsonl"
with fixture.open("w", encoding="utf-8", newline="\n") as handle:
    for title, text in documents:
        tid, text_id = pack.hx(pack.norm(title)), pack.hx(pack.norm(text))
        if tid in seen_titles or text_id in seen_texts:
            continue
        seen_titles.add(tid)
        seen_texts.add(text_id)
        handle.write(json.dumps({"id": "wiki:" + tid, "text": text},
                                ensure_ascii=False, separators=(",", ":")) + "\n")
assert len(seen_titles) == len(seen_texts) == 60
assert fixture.stat().st_size == 1157213
assert hashlib.sha256(fixture.read_bytes()).hexdigest() == "002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca"
print(fixture)
PY
```

### 3. Repeat the verified deterministic campaign

```bash
python research/cog-structure-004/deterministic_campaign.py \
  --validation-jsonl /tmp/cog-structure004-public-inputs/dev.jsonl \
  --output-dir /tmp/cog-structure004-deterministic-results \
  --wall-seconds 1200 \
  --secondary-blackwell
```

This performs the three native compiler controls and conditionally repeats all
five original arms. It does not train a language model beyond the preflight's
two optimizer updates.

### 4. Reproduce the rejected forward-only candidate

This command preserves the failed execution experiment for reproduction. Its
native and capture admission passed, but the rotation/gain 0.2 result prevents
accepting this policy as the shared correction.

```bash
python research/cog-structure-004/forward_only_campaign.py \
  --validation-jsonl /tmp/cog-structure004-public-inputs/dev.jsonl \
  --output-dir /tmp/cog-structure004-forward-only-results \
  --wall-seconds 1200 \
  --secondary-blackwell
```

A completed diagnostic is not automatically an admitted candidate. Read
`candidate_native_admissible`, `candidate_capture_admissible`, `candidate_selected`
and each worker's report. All-five-arm success is recorded separately as
`secondary_blackwell_five_arm_qualification_passed`. The general
`qualification_passed` field remains false because this scoped campaign does
not discharge the original T4 requirement or broader training qualification.

The original T4-only baseline remains available through `run_diagnostic.py`:

```bash
python research/cog-structure-004/run_diagnostic.py \
  --validation-jsonl /tmp/cog-structure004-public-inputs/dev.jsonl \
  --output-dir /tmp/cog-structure004-original-t4-results \
  --wall-seconds 1200 \
  --test-contraction-control
```

This legacy baseline launcher has its original hardware gate and captured-input
replays. Its conditional qualification covers native only. It is not the
Blackwell deterministic five-arm campaign above.

## Public CPU checks and evidence boundaries

The public test set contains **40 tests**: the 38 diagnostic/oracle/layout/
compiler-policy tests, plus two production-worker source-selection regressions.
The two new regressions reproduce the safe-path/shadow-module condition and
check rejection of an already loaded conflicting module. They do not execute a
model or claim GPU parity.

```bash
PYTHONPATH=research/cog-structure-004 python -m unittest -v \
  test_scan_oracle test_tensor_capture test_native_isolation \
  test_compiler_policy test_forward_only_source_selection
```

Earlier reports counted a broader CPU validation set that included additional
packaging/runtime checks. Those counts must not be substituted for this public
suite's 40 tests or for numerical GPU qualification.

The forward-only CPU wiring smoke additionally passed 48 exact comparisons on
two actual captured-input files, using `aot_eager` for the affine forward on CPU.
That is separate wiring evidence, not the GPU Inductor candidate result or part
of the public suite's 40 tests.

Keep original failed and successful receipts, source hashes, input hashes,
execution policies and fresh captures. `diagnostic_complete` means that the
measurements finished; only the explicit admission and qualification fields
establish which gates passed. Numerical qualification, original-hardware
reproduction, training speed, convergence and model capability remain distinct
claims. No full training is started by any command in this document.
