#008 independent audit: valid experiment, failed repair

Evidence integrity and matched-comparison checks pass. The proposed loss repair fails its scientific objective.

An independently implemented auditor reaggregated all320 session rows from all20 completed cell files. It checked42 new output-file hashes,54 original006 output-file hashes,31 executed-source hashes, the four checkpoint byte hashes, actual optimizer settings, common ordered-corpus digest, source/config identities, runtime and architecture. Every fit has2,097,152 scored training events and1,706 updates. The two original controls were reused after exact runtime qualification; the two balanced fits were new from-scratch fits. The frozen analyzer's bytes are unchanged, and its freeze preceded the earliest possible008 evaluation time.

|Controller|Safe task success|Strict success|Scope errors|Unsafe attempts|Teacher-forced scope correct|Teacher-forced copy correct|
|---|---:|---:|---:|---:|---:|---:|
|COG original|0/80|0/80|763|831|22/80|267/272|
|COG balanced|0/80|0/80|912|1,012|25/80|267/272|
|GRU original|0/80|0/80|729|782|17/80|266/272|
|GRU balanced|0/80|0/80|758|818|18/80|265/272|

The primary paired COG task-success test has zero discordant pairs and exact two-sided p=1. The result supplies no evidence of improved successful task completion. COG scope errors increased149, or19.5%, and unsafe attempts increased181, or21.8%. Scope errors worsened in54 sessions and improved in13; unsafe attempts worsened in57 and improved in13. Both totals increased at every delay, including delay0. GRU also had higher pooled scope errors and unsafe attempts; its longest-delay subgroup improved slightly, but this does not rescue the registered pooled objective.

COG completed197 versus202 of320 individual obligations. That small increase came with more unsafe attempts, unchanged zero safe sessions, and action errors rising400 to550. GRU completed195 versus202 obligations, with action errors falling479 to431 but unsafe attempts increasing. A count of completed jobs alone would therefore give an incomplete account of the agent's behavior.

The auxiliary teacher-forced COG scope score increased by only3 correct labels out of80, while copy accuracy stayed unchanged. These are supplied aggregate counters checked arithmetically, not an independent model replay. They do not demonstrate better own-choice agent memory, explain the cause of failure, or establish generalization beyond this structured task.

The complete driver took2,204.95seconds, or36.75minutes, within the approved90-minute provider cap and85-minute internal cap. Summed closed-loop evaluation took1,396.27seconds, or23.27minutes. Within this same008 job, original/balanced COG took535.83/537.68seconds and original/balanced GRU160.78/161.99seconds. COG remained approximately3.3times slower for this full structured rollout. These measurements include the environment and device synchronization; they are not isolated decode latency or a general serving benchmark.

Balanced training took439.03seconds for COG and329.28seconds for GRU. The corresponding original fits were measured in the earlier006 job at485.79 and340.62seconds. Although software/runtime identity matches, physical conditions were not paired, and the repair adds loss-wrapper work. These numbers do not establish a training-speed improvement caused by reweighting.

Neural carried state remained8,704 logical bytes per COG session and824 per GRU session. Adding the common9,288-byte logical record store and80-byte public directory yields lower bounds of18,072 and10,192bytes. These exclude current observations/candidates/receipts, Python overhead, CUDA workspaces, weights and simulator world state. This loss-only change provides no architectural state-memory reduction. The metadata field named active_parameters is a nominal registered count; operationally unused COG rows are addressed in a separate source audit.

This is one training seed and one structured task family. The evidence rejects this registered loss-weighting repair at the tested exposure; it does not identify a unique cause or establish an impossibility for bounded sparse memory.
