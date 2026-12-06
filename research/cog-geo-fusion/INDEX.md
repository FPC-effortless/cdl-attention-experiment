# COG geometric cross-layer communication — evidence index (2026-12-06)

Source lineage: [COG-MOLT-001 PR #159](https://github.com/FPC-effortless/cdl-attention-experiment/pull/159), native model blob `31c3555521469425d884c700aed01b48c4fab50e`.

- [COG-GEO-001](cog-geo-001/PROTOCOL.md): geometric routing, 9 engineering tests; zero training updates.
- [COG-CROSSLAYER-001](cog_crosslayer_001/README.md): HH transcription, communication and restore audits; no trained qualification.
- [COG-GEO-FUSION-001](cog_geo_fusion_001/README.md): adapter/fixture engineering verification.
- [COG-GEO-FUSION-002](cog_geo_fusion_002/README.md): exact native integration, causality, state, gradients, CPU latency and GPU campaign specification.
- [Value audit](cog_fusion_value_audit/results.json): training-step timing and carried tensor state, 3 seeds; not convergence evidence.
- [Integrity manifest](SHA256SUMS.txt) and original archives under `archives/`.

Negative findings: 32-byte fusion prefill and decoding regressions; longer commit interval improves CPU prefill but may delay useful feedback. Neither GPU quality nor time-to-quality is established. Lean drafts are not checked. No trained fusion weights exist in these packages.

Joint research index destination (access currently denied to this chat): https://chatgpt.com/space/page_cddf261bed8c819192349736f0a355bb .

## Preservation standard
GitHub is the source-of-record for code, configurations, reports, run receipts and reproducible workflows. Use GitHub Actions CPU for most substantive CPU experiments, with durable checkpoint/log export; local transient execution only for preflight. Use authorized GPU infrastructure for full GPU training. Preserve successful, negative, interrupted and failed experiments; record source revision, dataset and split identifiers, seeds, environment, metrics, logs, checkpoints and SHA-256. Mirror full evidence and checkpoints to the user's private Google Drive; do not publish credentials, private data or restricted inputs in the public repository. Register each work item in the existing joint index, or explicitly record the access blocker. Actions artifacts expire: export to persistent storage before expiry. Never mark a run completed merely because a workflow was created. Every report must carry verified links and archive status, with unresolved transfers identified.
