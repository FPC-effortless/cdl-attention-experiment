# THINK-HH-U-009A–C — contribution-grounded verification and fixed-source query switching

## Decision
Completed component investigation, qualification HOLD. 72 scorer fits: 30 A (real bank plus isolated-event BCE), 24 B (payload/strength-controlled triplet ranking), 18 C (fixed-source two-query ranking). No new full COG model, backbone training, autonomous rule discovery, language-retention benchmark or canonical merge. Retain Delta64 and recency attention as references; banked memory and provenance sidecar are experimental. Exact source event separation is an audit intervention, not deployed functionality.

## Custody and design
The 005/006/007 archives' 755/301/290 declared member hashes and 008D's 59 hashes passed (1,405 inherited checks). Six exact hard-CE 007B b4/b8bal parent checkpoints with 5101/5107/5113 inherited seeds verified against 007B receipts and 008D LOCK. The latter is also packaged. The prior input scan and an independent byte-split audit used 355 recorded tape files: 635,840 rows, 570,717 unique canonical final tables. The new 009A, B, C tables number 8,192, 2,560, 2,560 respectively, mutually disjoint and disjoint from these prior files; 6,656 stress worlds (original plus paired value-changed table), 26,624 answer targets reconstructed independently. Original repeated same-owner A→B→A and different owner A records are generated deliberately. Train only familiar names and two syntaxes, 2,304 original training worlds; the original train counterfactuals are stored for the split audit but not used in training. A seven test panels of 256; B/C five fresh 256 panels each; B/C designed after reviewing prior outcomes and not a sealed external confirmation. Paired per-world bootstraps conditional on the same three inherited seeds, not independent seed uncertainty. Data and source pins precede respective training.

## Mathematics
For fixed keys/gates and zero initial state, M_t=(I-g_t k_t k_t^T)M_(t-1)+g_t k_t v_t^T. Backward query adjoint gives coefficient c_(b,t)=g_t <a_t,k_t> and a_(t-1)=a_t-c_(b,t)k_t, initialized with the actual read query per bank. Thus per-event sum c_t v_t is the contribution surviving all later writes; actual mixed read equals their sum. Current event strict dominance = latest queried record contribution L2 norm > half sum of norms of all per-record vectors (and nonzero). This is a representation-dependent linear attribution proxy, not semantic source entailment. A trains equally sized 7,073-param scorers on real mixed banks and source-isolated challenge labels; answer-correctness vs provenance labels, zero trace vs clock vs full learned trace. Actual inference uses shared query/reader and no event boundaries. The extra 8 payload channels (learned linear projection 96→5 and [1,t/128,(t/128)^2]) commute with the fixed delta recurrence; offline contractions over 99 coordinates are an efficient training diagnostic only. Deployment uses 64×24 FP32 matrix total 6 KiB, versus 64×16 4 KiB; 64×8×4 = 2,048 additional bytes. Plus clock and last-four-byte bookkeeping; no unbounded event history. Clock-only can store three added coordinates (768 bytes). Protected reference is an affinity-weighted read of the same authentic trace, not an independent trusted source.

## A — actual bank arbitration
Each fit 256 updates x (64 actual query groups + 64 isolated-event groups), 983,040 total group presentations. BCE labels are either unrestricted decoder correctness or contribution-dominance/current event. Fixed affinity mixture vs new scores (affinity + log sigmoid validity). 768 strict pairs per panel per arm (256 shared worlds x 3 seeds).

| Method | b4 held s0 8 | b8bal held s0 8 |
|---|---:|---:|
| Original top1 | 618 | 629 |
| Fixed all | 671 | 664 |
| 009A correctness no trace | 672 | 665 |
| 009A provenance no trace | 682 | 661 |
| 009A provenance clock | 684 | 662 |
| 009A provenance full tag | 682 | 656 |
| 009A correctness full tag | 679 | 666 |
| Historical 008D full correctness selector | 690 | 668 |
| Historical 006 Delta64 | 702 | 702 |
| Historical 006 recency attention | 768 | 768 |

Historical controls are exact recovered weights with different continuation lineage; not new matched fits. A full tag vs fixed all delta +1.43pp b4 95% conditional world bootstrap [-0.26,+3.13]; -1.04pp b8bal [-2.34,+0.26]. No demonstrated replacement. Full tag provenance precision/recall at .5 on held s0 8: b4 .707/.715, b8bal .728/.725; correctness no-tag precision/recall .432/.859, .386/.823. Labels are dominance proxy. Strict-dominant bank exists for b4 998/1536 questions at 8, 476 at 16, 220 at 24 familiar; b8bal 1118,617,439. These load/domain panels differ. At 16, b4 full tag 588/768 vs fixed 570 and historical 008D 592; at 24 b4 605 vs fixed 613. On second syntax at 16 b4 tag 630 vs fixed 592, old 008D 637. At held s2 8 b4 tag 357 and b8bal 308; generalization poor. See SUMMARY.json for all panels, counterfactuals, same-answer cases, paired confidence intervals. A isolated latest vs same-valued stale and wrong-owner source discrimination was extremely strong even with no trace, so it cannot isolate provenance from contribution strength.

## B — normalized trace, no payload/confidence/affinity/strength
24 fits x 256 x 128 triplets = 786,432 triplet presentations. Each triplet uses actual surviving source contributions (latest target, old same-valued target, different same-valued owner) from the strongest per-event bank under the original query. This construction uses oracle source spans, not autonomous bank selection. Only common query and normalized projected evidence/clock traces plus same protected reference are visible. The no-trace arm ties across every candidate. Ties not counted as success.

| Mode | b4 strict current outranks both | b8bal strict current outranks both |
|---|---:|---:|
| No trace | 0/768 | 0/768 |
| Clock | 673/768 | 684/768 |
| Local evidence only | 670/768 | 556/768 |
| Full | 741/768 | 718/768 |

Full vs clock +8.85pp [+5.99,+11.85] b4; +4.43pp [+1.95,+7.16] b8bal. Explicit-query shuffling barely changes full result (741 and 717 respectively); reference shuffling similar. Query-conditioned contractions already contain query information; these controls do not erase that information. Wrong-owner-later subgroup (clock vs full) b4 94/189→171/189; b8bal 106/189→160/189. Third syntax generalization much worse (full b4 465/768 vs clock 655; full b8bal 512 vs clock 637). The first permutation evaluation interrupted after 19 of 24 mode checkpoints were saved. Preserved exact original source/lock/log/checkpoints, recovered saved fits (not retrained) and completed 5 missing fits under same deterministic recipe. Maximum float32 candidate permutation score discrepancy 3.8147e-6, within separately recorded 1e-4 engineering tolerance. Identity-only near ties cause 385 preference comparison changes across all B panels and seeds; do NOT claim strict rank parity for that arm. Full and clock have zero preference changes. B protocol says four panels but enumerates five, and all five listed panels ran. No data changes on resume.

## C — same fixed source matrices, two same-valued owner queries
18 fits x 256 x 64 worlds x 2 queries = 589,824 source targets. Isolate surviving contribution from each of two same-valued current owner records; select one source bank by total write-gain mass before either query. Both fixed source matrices are unchanged across questions, independently checked by direct recurrence with zeroed payload outside source. Candidate value and decoder confidence excluded. Source isolation is diagnostic only. Strength arm sees query, norm, affinity; trace sees query and normalized tag/clock; combined sees both. Correct source must switch on both questions, ties fail. All share identical params/exposure. No source index used as input.

| Method | b4 held s0 8 | b8bal held s0 8 |
|---|---:|---:|
| Affinity | 237 | 282 |
| Read norm | 614 | 512 |
| Learned strength | 645 | 547 |
| Normalized trace | 602 | 489 |
| Combined | 695 | 635 |
| Fixed query | 0 | 0 |

Combined vs strength +6.51pp [+4.17,+8.98] b4; +11.46pp [+8.85,+14.19] b8bal. But in the subgroup where all four candidate/queried decoder predictions are the identical correct byte, b4 strength and combined both 84/104, b8bal strength 103/131 versus combined 101/131. Same-value world generation does not guarantee same decoder argmax; disclose conditional denominator. On held syntax2 at eight combined b4 505/768, b8bal 377/768. At 16 original combined 700/768 and 645/768, familiar24 combined 686/768 and 671/768. This confirms query-dependent source matching in separated contributions, not autonomous provenance verification in real mixed banks. Explicit-query swap of raw query representation (leaving query-dependent reads unchanged) remains relatively weak; full fixed-query read fails by construction and demonstrates necessity of changing some query-conditioned information. C candidate permutation max error 1.91e-6, zero preference changes.

## Engineering and verification
Independent raw-data audit and fresh reloaded inference replayed 7,349,760 saved prediction and diagnostic scalar values; all saved floating scores and discrete outputs reproduced exactly on the same environment. All 72 weights and optimizer checkpoint hashes checked. Separate compact-state replay with 7-byte chunks and raw byte position carry, across all seven A panels, 6 parents x 8 worlds x 2 queries = 672/672 answer predictions match offline. Max streaming state and tag read error 1.4305e-6, max value read error 5.3644e-7, score max error 3.8296e-6. Exact per-event coefficient decomposition max error 8.3447e-7 for A. CPU one-thread batch-one acquisition and read at one 24-owner stress history, 30 interleaved repetitions per seed, means of per-seed medians: b4 top1 .6052ms, fixed all .6347ms, tag all .8604ms; b8bal top1 .6158ms, fixed all .6150ms, tag all .8567ms. Implementations use dense CPU operations; no latency qualification; measured overhead on b4 vs fixed all about 35.6%. Not a production or equal-compute speed comparison. No independent external reviewer, GPU run or formal model release.

## Next direction
Evidence tagging is useful as a diagnostic/auxiliary state, not a qualified verifier. Most useful next experiment: train the writer jointly to produce stable current-identity/version witnesses from raw bytes, test live mixed-bank source attribution and counterfactual removal of the actual current contribution vs matched unrelated source, with duplicate values and revision plus held syntaxes. Match state budgets including metadata and compare no-tag and recency attention. Do not permit audit parser, oracle source isolation or answer labels at inference. Require strong direct retrieval first, then same-checkpoint thinking loop-on/off, independent confirmation, language retention and autonomous discovery. Current architecture decision remains HOLD.
