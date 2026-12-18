# CMT Tiny Shakespeare run ${GITHUB_RUN_ID}

- Commit: ${GITHUB_SHA}
- Ref: ${GITHUB_REF_NAME}
- Verification result: \failure
- Training result: \skipped
- Runner: GitHub-hosted CPU
- Arms: CMT-001 reference, CMT-002 native, centroid, full GQA, local GQA
- Seeds: 17, 29, 43
- Targets per seed and arm: 262144 byte targets

Binary seed-17 checkpoints are preserved in Actions artifacts.
