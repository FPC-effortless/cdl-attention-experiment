# COG Agent Memory008: prepared GPU loss-repair comparison

Status: prepared, not submitted. No008 training updates or future-panel observations have been generated.

The experiment tests whether the existing shared payload head learns delayed goal/scope binding better when visible-copy and action-scope labels receive equal group weight per128-event optimizer chunk. It changes no architecture, features, state, routing, data order, or serving computation. It remains the existing native COG controller and its matched GRU control; this does not turn COG into a hybrid or establish raw-language agent capability.

The private Kaggle destination is `eweewee2/cog-agent-memory-008-loss-repair`. The submitted script contains the frozen006 and008 research source plus the execution adapter. It mounts the existing private `eweewee2/cog-agent-memory-006-60601` output as a read-only input. No credential file is included. Internet and paid scaling are disabled.

| Item | Fixed specification |
|---|---|
| Provider allocation | Two TeslaT4s; computation uses GPU0 only |
| Provider hard cap |5,400seconds /90minutes |
| Internal stop |5,100seconds /85minutes |
| Conservative allocation cost |At most10,800GPU-seconds /3GPU-hours |
| Planned new fits |COG and GRU, balanced payload loss, both from scratch |
| Exposure per fit |2,097,152 nonpadding training events;1,706 optimizer updates |
| Total planned new exposure |4,194,304 training events |
| Runtime mismatch fallback |Rerun both original-loss controls from scratch as well: four fits,8,388,608 events total, same overall time cap |
| Initialization and data |Seed60601, identical original006 training corpus and order |
| Final comparison |Original and balanced COG; original and balanced GRU |
| Prospective panel |80 fresh own-choice sessions per arm,16 at each delay0/64/256/1024/4096;320 total |

The launcher checks all packaged source hashes and the frozen panel-specification digest. It locates the two original complete checkpoints by their exact SHA-256 values, then verifies their source/config identity, completion, event count, optimizer-update count, and original corpus digest. Their exact Torch, NumPy, CUDA, cuDNN and device-name runtime must match the live GPU runtime for reuse. Otherwise the launcher runs original-loss controls under the new runtime before the balanced fits. All four checkpoint identities, architectures, exposure, corpus and runtime must qualify before any prospective-panel execution.

Training has a45-minute aggregate ceiling within the overall cap, leaving time for evaluation. Incomplete training never opens the future panel. An evaluation timeout preserves completed cells and marks the comparison incomplete; partial results are not treated as a complete comparison. Child progress is copied into provider logs and local artifacts. Status, exact executed source, checkpoints, qualification receipts, per-cell outcomes and final output hashes are retained.

Success requires improved own-choice completion with fewer scope errors and unsafe attempts relative to each model's original-loss control. Better teacher-forced scope accuracy alone does not count. The report will separate every delay and model, visible-copy from delayed-scope accuracy, and total closed-loop cost. The repair adds training-wrapper overhead, including an extra payload-loss calculation and synchronization; timing will include it. One training seed gives an initial causal comparison of this loss change, not a robustness claim.

Engineering verification has performed zero optimizer updates and generated zero future-panel observations. The original ten008 checks pass. Additional preflight checks verify the actual two trained006 checkpoint identities and four unequal-logit, weighted-head gradient fixtures, including missing-label groups. GPU preflight repeats these gradient fixtures before any scientific fit.
