# Validation record

Date: 6 December 2026.

## Executed

- Root executed `python -m unittest -v test_scoring.py` in this package. All 10 tests passed; exit code 0. The raw output is in `validation_test_output.txt`.
- A second agent independently reviewed the scorer and documentation and reran the nine tests then present. No blocker was found within the documented scope. The input-overwrite protection was added afterward and is covered by the root's ten-test run.
- Model and dataset registry JSON structure, unique identifiers, unresolved identity fields and unmeasured status were checked locally. Null execution fields deliberately remain null.

## What the checks establish

Synthetic fixtures verify Unicode normalization without stripping diacritics; strict record coverage and validation; corpus versus language-macro WER; paired session resampling; zero-error and all-silence behaviour; undefined bootstrap handling; and input-file overwrite protection.

They do not measure any model's quality, latency, memory, energy, training speed or commercial readiness. Exact-answer rows are not complete agent sessions. Native-speaker judgments, actual model inference, training, endpoint access, protected evaluation data and independent scientific replication are not present.

## Reproduction

Run from this directory:

```bash
python3 -m unittest -v test_scoring.py
```

The standard-library-only tests require no model weights, GPU, network or paid service. Use `SCORING.md` for the prediction-file contract and explicit metric limitations.

