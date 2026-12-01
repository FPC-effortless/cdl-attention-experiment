# Original archive custody — 2026-12-01

GitHub research branch `research/cog-pixel`; durable ledger #158. Public source/result transfer is distinct from original checkpoint custody. The exact original archives are verified in the user's private ChatGPT Library folder `COG-Pixel Research Evidence` after full byte readback. No private file IDs or credentials are published here. The owner or another authorized agent can use that folder to materialize the original files; names, bytes and SHA-256 below establish identity. Github release asset/LFS upload remains open for large originals. Do not use a retrained substitute as the original weights. Existing PIXEL-001 engineering and PIXEL-002/003 noncheckpoint evidence were committed previously.

| Archive | Bytes | SHA-256 |
|---|---:|---|
| COG_PIXEL_001_ENGINEERING.zip | 19992 | fda7df5cb553c8b388de5521dd18eae99c851610cdff514cee11b8206e0e6727 |
| COG_PIXEL_002_EVIDENCE.zip | 76494696 | 7dd44a7b6b1e8ede4ae013420bfa23fcf09a03c9fdf019edc483d34673bf48bd |
| COG_PIXEL_003_EVIDENCE.zip | 63548539 | 437ee1d8c16c0a7c4e371607e35a3f18b32af095ed4dcca9b174dd539fb8aac0 |
| COG_PIXEL_004_NONCHECKPOINT.zip | 565779 | c0c0ca59a3680a684890de9bcaddb0f751e7f3ce26f406efcd249c02690a5209 |
| COG_PIXEL_004_WEIGHTS_096.zip | 50435695 | fa9310ba181eab110e76c1bb39b872c020ec5359b3128f675ecfc5e4bfd10651 |
| COG_PIXEL_004_WEIGHTS_192.zip | 50439228 | 2f0d3e5658beccd48a9b3402d64299aafd6327a961d4482536872c7804079e96 |

Readback: all six outer digests, sizes and ZIP CRC passed. PIXEL-001 12/12 entries; PIXEL-002 149/149 (plus nested older 12/12); PIXEL-003 121/121; combined PIXEL-004 171/171 including 16 exact weight files. 38 original trained snapshots (22 historical + 16 new). This is owner-scoped private custody, not proof that arbitrary GitHub readers can retrieve those weights. No release asset upload endpoint was available in this connector; direct runtime git network unavailable in prior attempt. Do not claim GitHub binary custody until readback is complete.

## Transfer to persistent GitHub release
Use an authorized network-enabled GitHub environment with `gh` authenticated for FPC-effortless/cdl-attention-experiment. Verify permission, dataset/source rights, approved public or private release scope and exact branch/source commit first. Do not expose private evidence without clearance. The owner-authorized repository is public. `publish_archives.sh` is a transfer helper only; it does not train, merge, create or publish a release. A maintainer must first create a suitable draft or approved release, then call helper with exact tag and directory holding six verified archives. It refuses existing same-name assets rather than overwriting, checks source hashes before upload and downloads all uploaded files to verify bytes. In case of failure keep asset identity and continue carefully; inspect existing assets, compare hashes and do not delete or replace historical evidence. The script was syntax-checked locally, not exercised against GitHub Releases. After success, record exact release asset URLs and verification receipt in #158.
