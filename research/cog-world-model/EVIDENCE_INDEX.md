# COG-WM and ADM — original evidence custody index
Date: 2026-11-30. User-directed preservation of the full conversation research lineage. This index is metadata, not a claim that the archives are uploaded. The source repository is public; binary checkpoint transfer from the local runtime is not available via the connected GitHub API. Do not confuse index custody with full byte custody.
All six originals passed zip CRC validation and all included manifest entries matched SHA-256 (570 total). 590 archive entries, 152 .pt entries including duplicate parents. WM-001 has only source hash coverage, not retained weights.
| Archive | Bytes | SHA-256 | Entries | manifest checks |
|---|---:|---|---:|---:|
| COG-WM-001_evidence.zip | 38838 | 7bf36d0107d9ba5130e2fe355add3e6389b8b7f1ccea252ff8d04d4f5795c37e | 18 | 3 |
| COG-WM-002_evidence.zip | 60262346 | 0423c62201b4197d00ba46daecb45ea50890d445def52d7bab7fd3dca9170a8f | 61 | 60 |
| COG-WM-003-006_evidence.zip | 72183321 | 0d39dd0f97bf522319eda3151fb25461f9d65bb245b3057059445f42a665cf25 | 355 | 354 |
| COG-WM-SCALE-001_evidence.zip | 238833291 | 440a83d62a4f71482623620d40c84a0e7f03df592d782eb3135dabe400ccbfc8 | 63 | 62 |
| COG-WM-SCALE-002_evidence.zip | 53609912 | b5f245c0a5f92491607ae82e82c3ddfdc32b54300c9ad4d295f63de12ccf089d | 18 | 17 |
| COG-ADM-001-008_evidence.zip | 153780219 | 1dc80653500cae701cbe9d1cc6b7ef203e4ffb2b2276f77da58cdf90ec0247b7 | 75 | 74 |

## Research lineage (historical reported results; not independently re-trained)
- WM-001: 12 freshly trained HH/U/GQA/GRU models; ring dynamics. U self-fed 32-step 36.33%, blind 11.20%. No historical checkpoint retained.
- WM-002: 15 fits; U self-fed 64-step 94.99%, blind 32-step 12.43%; added latent-consistency objective did not solve blind prediction.
- WM-003–006: 99 neural fits (21+24+27+27). WM-006 paired hidden-law controlled discrete dynamics, U full state 97.66% entire 256-step trajectory after 128 quiet steps, HH 97.98%, explicit history control 100%. Outcome-supervised dynamics/frozen backbones.
- SCALE-001: 9 fits, continuous nonlinear oscillator; improved 1.20M U fresh 24/128 NRMSE 0.1392/0.2474, GRU 0.1533/0.2732. Raw 10.29M run not trained on improved objective. Supplied physical representation.
- SCALE-002: four matched continuations, richer amplitude increased independent cubic information, U 24-step NRMSE 0.1314, GRU 0.1618, single seed.
- ADM-001: exact sufficient statistics accumulation. ADM-002: retain deterministic solve (neural inverse weaker). ADM-003: online identification given known basis. ADM-004: surprise-triggered revision. ADM-005: coupled physical systems with supplied basis. ADM-006: 9.34M width calibration, not scaling qualification. ADM-007: learned nonlinear basis (3 seeds), 128-step mean NRMSE 0.05564 on clean support. ADM-008: candidate planning, learned nonlinear basis 79.56% optimal candidate vs known basis 95.44%. Total 13 neural fits; the learned basis and COG gate were separately trained.
- ADM-009: new prospective integrated test; joint basis and causal reliability/retention learning, independent corrupt observations, unannounced changes and extra nonlinear term. Train with free-rollout and query losses. All learned/analytic controls must be reported, with fresh IID/OOD evaluation. No claim of final competence or scale advantage until demonstrated.

## Admission and preservation rules
Preserve original ZIP bytes. Split into <=50 MiB binary parts before Git storage; reconstruct and check SHA-256, then verify internal manifests. Commit source, per-seed metrics, logs, checkpoints and protocol. Use a separate access-controlled repository for sensitive binary evidence; a branch of a public repo is public. No merge or canonical promotion. Full binary remote custody remains pending until independently retrieved and hashed.
