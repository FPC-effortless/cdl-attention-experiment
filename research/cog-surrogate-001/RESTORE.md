# Restore this unpublished branch

The delivery archive contains this study directory and a Git bundle with the reconstructed commits. The bundle preserves the actual commit objects; it is not merely a ZIP of working files. Its prerequisite is repository commit `d59cba0d1f02f1606df81fe8b368403022aa6944`.

In a checkout of `FPC-effortless/cdl-attention-experiment` containing that prerequisite, verify and import the bundle using its actual extracted path:

```bash
git bundle verify /absolute/path/cog-surrogate-001-reconstructed.bundle
git bundle list-heads /absolute/path/cog-surrogate-001-reconstructed.bundle
git fetch /absolute/path/cog-surrogate-001-reconstructed.bundle research/cog-surrogate-001:refs/heads/research/cog-surrogate-001
```

Do not force an existing branch over a different head. Inspect an existing branch before deciding how to recover. After selecting the imported branch, verify `SHA256SUMS` in the study directory. These are local recovery steps; publication is a separate operation subject to the conversation's authorization and tool controls.

If a Git bundle cannot be used, the study files remain independently available in the archive. Verify their manifest before running the README reproduction commands. Importing those files into a new commit preserves file contents, not necessarily the original reconstructed commit identity.
