# THINK-HH-U-010A/B — Joint writer/witness and objective separation

## Status
Completed 30 new local CPU component continuations; full Thinking COG and canonical promotion HOLD. No full Native/Unified language-model weights, language retention, autonomous rule discovery, or independent external replication. Exact historical 009 parents (Delta64 and b4 seeds 5101/5107/5113; historical attention controls). Different earlier training histories, so cross-family ranking is descriptive. A = 18 fits; B = nine b4 objective variants + three recency-attention CE controls. Every fit 384 updates, batch 32 worlds, two answer targets, AdamW .0007; 737,280 answer presentations total. Same raw examples/order/counterfactual selections per seed across all 30. B is a prospective extension after observing A. Neither family is a complete COG language model.

## Method
Original 4 KiB matrix: 64 x 16 FP32; b4 partitions into four 16 x 16 banks. Wide CE and joint arms use identical 6 KiB architectures (64 x 24 or four 16 x 24); learned eight extra witness projections and linear time conditioning; joint train writer, router, retrieval and decoder. Parameters delta base 43,857/wide 51,163; b4 base 45,137/wide 52,443; attention 43,858. CE only control has inactive identity/version heads, but equal total allocated parameters with joint. Witness decoder residual and candidate scorer start at zero output. No oracle addresses, source boundaries or version labels used in inference. Raw byte inputs use predefined record grammar and evidence/query framing. Identity/version labels and exact per-bank current-record attribution are supervised training targets, not evidence of autonomous discovery. Training labels identify latest byte position, not an authenticated source version. Base b4 uses affinity-weighted mixture, not original hard top-1. Current-source dominance is a norm proxy: latest record's weighted surviving value contribution norm exceeds sum of norms of all other record contributions. Mixture of read vectors only, not exact decomposition of nonlinear output probabilities. No candidate fragments isolated at inference.

A initial evaluation 256 worlds/panel x 3 seeds. Each world includes A->B->A stale revision, another owner sharing original value, two queries (half same-answer), and a counterfactual changing only the queried target's latest value. Seven panels, held combinations 8/16 at syntax 0/1; held8 syntax 2; familiar24 syntax 0/1. Four thousand ninety-six training worlds plus 1,792 evaluation worlds, both original and CF tables unique and disjoint from 649,152 historical recorded inputs (378 files, 584,029 distinct). B uses same locked training data, 896 fresh test worlds across same seven panels; 1,792 new disjoint tables vs 660,928 recorded input rows. All 30 endpoints and nine frozen references tested on this new panel. Prior data files 355 hash-checked and 23 009 input files compared to archive; 346 original archive entries verified. Independent parser rebuilt 27,136 answer targets across A train/eval and B eval. A replay 18 endpoints, 967,680 values bit-exact; B fresh replay 39 endpoints, 897,792 values bit-exact. 1,865,472 total. Max A adjoint-vs-matrix error 2.146e-6. 010A prep initially selected the nested 008D manifest rather than root archive manifest, failed before dataset creation; preserved prep_attempt1.log and status_attempt1; corrected selector and clarified all eight channels receive learned time conditioning before prefit lock. No training reruns from that issue. Full historical lineage needs 005–009 data folders and archived receipts; not independent third-party audit.

## A development findings (all counts /768)
| Arm | 8 held s0 orig | 8 held s0 orig+CF | 8 held s0 source-dominant pairs | 16 held s0 orig | 8 held s1 orig |
|---|---:|---:|---:|---:|---:|
| Delta base |700|642|14|578|696|
| Delta wide CE |700|642|14|579|696|
| Delta joint |708|656|22|595|704|
| b4 base |653|588|219|559|632|
| b4 wide CE |670|557|260|593|632|
| b4 joint |631|519|387|555|608|

Four-bank strict-source dominance increased 260->387 but all-four-answer accuracy fell 557->519. Dominance is not necessary for correct output and is not provenance proof. In delta, substantial accuracy occurs with low strict source-dominance, especially at high load. Joint training with supervised identity/version is not a universal repair.

## B fresh panel (all counts /384, 192 same-answer worlds)
| Arm | held8 s0 orig | held8 s0 both | held8 s1 orig | held8 s1 both | held16 s0 orig | held16 s1 orig | familiar24 s0 both | familiar24 s1 both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen delta |346|318|346|324|299|304|203|198|
| Delta base CE |360|336|347|318|289|317|223|202|
| Delta wide CE |360|336|347|319|289|317|223|202|
| Delta joint |363|341|349|324|291|324|221|203|
| Frozen b4 |337|310|339|305|295|314|270|290|
| b4 base CE |310|271|305|273|260|294|262|284|
| b4 wide CE |330|273|308|250|302|274|216|185|
| b4 joint hard dominance |313|244|306|233|253|279|190|178|
| b4 identity/version only |322|243|266|195|244|265|174|165|
| b4 soft attribution only |343|286|336|262|295|317|213|196|
| b4 soft + identity/version |318|246|297|222|274|274|185|145|
| Frozen recency attention |384|376|331|316|380|327|321|228|
| Continued recency attention |384|378|334|323|374|327|292|204|

Soft attribution objective weights banks by surviving current-record norm times its within-bank fraction, normalized across banks with epsilon. It improves b4 wide CE on held8 s1 by +7.29 pp (95% conditional paired world-bootstrap [2.34,12.50]) and held16 s1 +11.20pp [5.47,17.19]; held8 s0 +3.39pp [-0.52,7.29]. Against frozen b4, soft held8 s0 orig +1.56pp [-3.13,6.51], orig+CF -6.25pp [-11.72,-0.78]; held16 s1 orig+CF -13.80pp [-20.05,-7.55]. Delta joint vs wide held8 s0 orig +0.78pp [0,1.82], orig+CF +1.30pp [-0.26,3.12]; not robust. Bootstrap resamples shared worlds conditional on three inherited seeds, not new initialization uncertainty. Identity/version only and combined soft+identity do not improve over soft alone. Same-answer worlds held8 s0 orig+CF: b4 parent 159/192, wide 134, soft 141, hard joint 120; delta wide 162, joint 165; continued attention 190. Joint identity head reconstructs both owners' two symbols on only 125/384 b4 and 105/384 delta; mean latest end-byte MAE 14.44/15.23 (at four-byte records, ~3.6/3.8 records). For held16 s0 joint b4 dominance 72/384 while correct orig 253; delta joint dominance 0/384 while correct orig 291. Gate 95% each seed across both trained syntaxes and 8/16 loads, revision 98%, fails. Attention control learns original syntax but second trained syntax weak seed 5107 (82/128 held8); unseen syntax weak for all. No selection.

## Cost
Batch-one, one query, original-syntax 24-owner 104-byte history (includes two extra revisions), 30 interleaved CPU repetitions per seed, mean seed median. Delta base .535ms, delta joint .639ms; b4 base .653ms, joint .769ms, soft .765ms; attention .357ms. FP32 matrix state 4/6 KiB; attention history payload 104*81*4 =33,696 B, 32.91KiB (excludes bookkeeping). No production speed claim; includes Python forward and acquisition, no gradient, exact sample and raw timings in COST.json. Timing performed after replay. No growing evidence log in witness recurrence, training/audit attribution only.

## Decision
Reject mandatory strict dominance and mandatory identity/version losses on current implementation. Retain Delta64 4KiB reference and frozen b4 reference; investigate soft attribution as developmental auxiliary but no promotion. Next proposal: distinguish write-time identity/version binding from read-time verification; independent protected latest-version witness and counterfactual query swap, compare learned joint payload vs separate key/value/witness heads under equal byte budgets. Include no-tag, shuffled-tag and same-value wrong-source/stale-version controls, avoid requiring mathematically dominant contributions as a correctness definition. Require fresh unseen syntax/revision competence and no language regression before integrating native HH/U; same-checkpoint loop-on/off and autonomous discovery remain gated. No paid compute or canonical merge.
