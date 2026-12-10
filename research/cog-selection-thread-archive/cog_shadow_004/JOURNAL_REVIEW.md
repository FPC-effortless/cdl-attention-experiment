# Independent internal journal and adjudication review

Date: 10 December 2026. Scope: the five files identified below. This reviewer authored the separate pure policy engine, but did not implement or edit the reviewed journal, outcome or scenario modules. This is internal code review and synthetic execution, not external replication or prospective model qualification.

## Finding and correction

One material continuity defect was reproduced. After the final revealed prefix contained 4,000 training targets per seed, complete endpoint rows could report only the fixture's 1,000-target acceptance floor and still produce a complete joint adjudication with one qualifier. The endpoint arithmetic checked the floor, but the journal did not bind terminal exposure to each seed's last observed prefix counter.

The parent corrected `append_endpoints`: a complete terminal row must now advance strictly beyond the matching candidate/seed's last prefix target count. The original reset reproduction is rejected, as is a plateau. A large exposure in other seeds cannot conceal the regression. Failed or incomplete endpoints retain their incomplete interpretation rather than being mistaken for complete terminal trajectories. Rejection happens before an adjudication event is written; the original five-event journal remained unchanged in the independent reproduction.

No unresolved material defect was identified within this review's scope after the correction.

## Boundaries inspected

- Initialization requires matching policy and endpoint cohorts, seed inventories, horizons and permitted evidence roles. Ranked ridge choices must match the authenticated historical artifact and explicit descriptor mapping; the code does not claim that declared candidate source mappings have been independently verified.
- This journal admits only archived-development and synthetic evidence. It cannot mark an offline replay as a real prospective commitment. A future live shadow integration still needs the separately reviewed COG-SHADOW-003 admission process.
- Canonical event bytes, the hash chain, exact event inventory, implementation identities and the separately supplied retained head protect the recorded sequence against changed files, stale heads and receipt substitution. This depends on genuine independent retention of the expected head; local hashes do not prove an external timestamp or honest source declarations.
- Raw prefix batches require every candidate/seed and individual monotonic resource counters before computing means. Loss and time are averaged; target exposure uses the minimum across seeds. The projected view therefore cannot hide a missing or regressing seed behind another seed's progress.
- Future and memory fields cannot enter prefix observations. Endpoint adjudication is unavailable until every declared prefix decision has been frozen. Different synthetic endpoint worlds sharing the same prefixes yield the same choices.
- Joint qualification requires every seed to meet all declared language and memory bars. Missing, failed and underbudget endpoints remain incomplete. Zero qualifiers leave miss rates null. Missing memory outcomes in the historical screening panel remain unavailable, not zero-valued memory failures.
- The scenario worlds, their adequacy labels, exposures and costs are expressly synthetic. The two-device BB assumption demonstrates accounting sensitivity; it is not a hardware requirement or measured cost for BB architectures. The historical ridge artifact is the only actual historical model used as a prior.
- Adjudication preserves zero budget credit, null realized savings and an explicit false scientific-adequacy-verification flag. Actual all-arm completion remains required independently of virtual policy choices.

## Executed independent checks

Ten targeted existing tests passed in **0.086 seconds**. They cover complete paired-seed inventory, individual seed regression, prohibited future fields, early endpoint access, changed event bytes, stale heads, immutable choices across endpoint worlds, all-seed memory qualification, incomplete outcomes and unavailable historical memory evidence.

After correction, two added targeted regressions passed in **0.035 seconds**: terminal exposure reset/plateau and a failed endpoint with partial exposure. The original reset probe was rerun independently and confirmed rejection with no new journal event. These are **12 distinct targeted tests**, overlapping the parent's suite; they are not twelve additional model experiments.

## Reviewed source identities

| File | SHA-256 |
|---|---|
| `journal.py` | `6882c2db39715281b9684e3fc1de10a1f7af8632fcc8fecc21bc9cb2a55a3b3b` |
| `outcomes.py` | `79ce268647d720db7ea4dd4bbec385cb0f0e711a66bed93af2efcfb6d3820777` |
| `scenarios.py` | `4d633bfed2c05d9b7fbd5a60af9864505090d08a6a2c62b6f0d525dd229eaebf` |
| `test_journal.py` | `ef8ca625394fb4bf8107dc8eb010083c8dd389cff9215977dc23ee6068db6ea1` |
| `test_outcomes.py` | `927fb23dc1cda2469f95ef8ed74b42b7714e5e4c9a4a0f575ee77768d8b68524` |

Changes to these files require checking affected conclusions again. Provenance truth, scientific adequacy, protected-data isolation outside the declared input views, independent receipt custody and actual measured resource accounting remain separate responsibilities; this review does not supply those evidence claims.
