# Complete COG-021 checkpoint archive

These 27 numbered parts reconstruct `COG_QUERY_SUPERVISION_021_evidence.zip`, containing the exact 210-file worker envelope and four provenance files. All 36 terminal and 36 step-900 checkpoints are included, together with source, raw fit results, timings, calibration and execution receipts.

- Archive bytes: **27,503,006**.
- Archive SHA-256: `ad322ec2abc9d01f08f5a1153456684406bfaf622d659b93e12beb02f53396d1`.
- Archive members: **214**.
- Immutable publication commit: `732111ab66584b111db2f5ee5028b5db2ec6ee3d`.
- [Creation manifest](MANIFEST.json): every part and member size/hash.
- [Remote custody receipt](../REMOTE_CUSTODY.json): successful readback and reconstruction from GitHub on 4 December 2026.

From the study directory, a standard-library Python verifier retrieves the exact immutable manifest and parts, verifies every identity, reconstructs the ZIP and checks all member hashes without extracting it:

```bash
python -B launch/verify_remote_custody.py \
  732111ab66584b111db2f5ee5028b5db2ec6ee3d \
  /path/to/new-empty-output-directory
```

No GitHub authentication or GPU is needed. Use a new or empty output directory. The original creation manifest describes local verification at packaging time; its `remote_custody_verified: false` field is historical. The separate later receipt records successful remote verification and leaves that original manifest unchanged.

The archive preserves raw execution evidence. Derived [results](../../RESULT.md), [full tables](../../RESULTS.md), [summary](../../SUMMARY.json) and [independent review](../final-review/INDEPENDENT_RESULT_REVIEW.md) are published alongside it. Scientific qualification is decided by those results and the frozen protocol, not by successful archive verification.
