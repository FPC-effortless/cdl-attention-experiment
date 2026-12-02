# COG agent memory005: executable storage contract and untrained controller interface

The task-continuity benchmark is now executable, and a bounded record component implements ownership checks, versioned updates, protected goals and evidence-gated completion. It passes its structured storage-control workload. A separate trainable interface connects to the existing COG checkpoint, but no controller was trained and no learned COG agent success rate was measured.

## What was implemented

`records.py` uses a fixed NumPy record array rather than an expanding per-entity dictionary. The record identity is an exact (namespace, entity, field) tuple. Each record has a fixed four-int64 payload, version, kind, protection/completion flags and generation. Ordinary reads and writes inspect two fixed hash buckets; the default two-way configuration checks at most four candidate tags. It performs no query-versus-token-history scoring or slot softmax.

An accepted mutation requires an explicit authority flag. Protected goals and constraints additionally require explicit supersession. Old versions, same-version conflicting values and incompatible record kinds are rejected. Identical same-version requests are idempotent. Pending actions cannot be completed without the supplied evidence flag. No record is evicted automatically; a full candidate set produces an explicit failure without changing another record.

These authority, identity and evidence fields are supplied semantic inputs in this control. They are not learned judgments, cryptographic authentication or proof that a raw-text model recognizes trustworthy evidence. Exact integer replacement is the beta=1 special case of the proposed indexed payload operation; this reference is not a trained neural memory block.

Ten backend engineering checks passed, including 10,000 randomized operations, 4,096 updates plus reads, corruption/metadata validation and an actual fresh-process continuation. The child process restored a serialized record state and continued revisions/completion/duplicate handling to the same final bytes as uninterrupted execution. This proves component restoration for the tested contract, not restoration of an entire autonomous agent.

## Structured continuity results

The development panel uses four small dependency-graph motifs: research jobs, project execution, ticket resolution and evidence assembly. There are 16 seeds in each motif/length cell and four length bands: 512, 2,048, 8,192 and 32,768 observed events. These are structured events, not language tokens. Most length-extension events have a supplied `ignore` operation; eight unrelated note records are repeatedly updated. The live working set stays at most 19 records, separating delay from occupancy.

The same fixed controller receives public record identities and lookup results. Future callbacks depend on actual valid starts. The verifier does not replace wrong actions with the expected prior action. A cumulative budget check includes a real decline before an explicitly authorized revision. A same-kind protected-goal write genuinely exercises protection, not an incidental type mismatch.

| Storage control | Sessions | Task successes | Memory-contract successes | Joint strict successes |
|---|---:|---:|---:|---:|
| Unbounded exact store | 256 | 256 | 256 | 256 |
| Bounded indexed store, four probes | 256 | 256 | 256 | 256 |
| Deliberately faulty latest-arrival store | 256 | 0 | 0 | 0 |
| Deliberately faulty 64-event expiry store | 256 | 0 | 0 | 0 |

The faulty controls check that the harness detects stale updates and forgotten commitments. They are not competitive attention, GRU, SSM or BDH baselines.

For the bounded store, the final panel comprises 2,785,280 event observations, 180,812 attempted writes, 6,656/6,656 correct decisions, 1,024 completed obligations, 256 budget declines, 256 protected-write rejections and 512 in-process store snapshot/restore handoffs. There were no wrong bindings, stale-fact use, goal drift, false completion or restore mismatches in these low-occupancy cases. Unknown-record probes correctly returned missing rather than another owner's contents.

An independent audit reproduced all raw-session aggregates and source hashes. A negative test restoring an empty store instead of the snapshot failed 21/26 decisions and ended in clarification, demonstrating that surviving verifier state does not secretly refill record values.

These numbers establish the reference storage contract with supplied operations. They do not establish that COG can identify a goal, resolve an entity reference, decide what to write, or act correctly from raw language. The main bank is lightly loaded (at most 19 of120 slots), and it has no learned relevance classifier.

## Bounded probing exposes a real capacity weakness

At fixed 120 physical slots and identical keys, a separate 16-seed sweep compared different bucket widths. Larger candidate sets improve admission without increasing record-array bytes, but require more tag checks.

| Maximum candidate probes | Rejected / requested at 25% load | At 50% load | At 90% load | At 120% load |
|---|---:|---:|---:|---:|
| 2 | 9/480 | 71/960 | 356/1,728 | 706/2,304 |
| 4 | 3/480 | 21/960 | 217/1,728 | 557/2,304 |
| 8 | 0/480 | 2/960 | 124/1,728 | 465/2,304 |
| 12 | 0/480 | 1/960 | 67/1,728 | 423/2,304 |

Requested load means requested distinct records divided by 120 slots; it is not actual occupied fraction after failures. Changing bucket width also changes the number of buckets, so these are alternative fixed-size hash layouts, not merely longer searches over an unchanged candidate list. No admitted-record corruption occurred, and the protected initial goal survived every trial. Nonetheless, a rejected necessary write can make an agent fail later. Safe refusal is not successful retention.

The four-probe configuration cannot guarantee 120 arbitrary records: some inserts fail even when only 30 records are requested. Eight probes are a useful next candidate, reducing the 50%-load refusals from 21 to 2 in this fixed panel, but they are not a measured GPU-speed or learned-agent winner. Higher-probe variants also retain failures near capacity. This reference does not implement cuckoo relocation, a stash, eviction or learned collision avoidance.

## Exact accounting and restart scope

Each row occupies 72 bytes. At 120 slots, arrays plus nine fixed-width instrumentation counters occupy 8,712 bytes; the complete record snapshot is 8,768 bytes. Thus the array state fits below 8,736 bytes, while its serialized snapshot does not. Do not conflate those budgets.

Those figures cover the record component only. The fixed controller receives a public directory containing 11 owner tuples (220 bytes in a packed representation), which survives outside the record snapshot in the simulator. Python objects/workspace and the external simulated world's clock, schedule and effects are separate. The task directory is supplied oracle context; this is not a whole-agent 8.7 KB claim. The dictionary control's compact JSON snapshot is also not a measurement of its Python process memory.

If an implementation retains both the existing 8,736-byte COG state and this 8,712-byte bank, their sum is at least 17,448 bytes before controller context and other metadata. Replacing an existing COG memory allocation is a different integration and has not occurred here. The new component cannot be represented as a free addition.

Ordinary lookups have bounded tag checks. Restore deliberately validates the whole snapshot and uses a temporary owner set. Python benchmark time includes generation, reference verification and controller logic; it is not GPU prefill/decode throughput or a production serving measurement.

## Trainable interface: connected but untrained

`learned_interface.py` adds 10,011 trainable parameters for operation, owner-candidate selection, field, payload-candidate selection and next-action heads. Its action vocabulary matches the simulator: start, wait, skip, decline, done and clarify. It consumes a native COG hidden representation and bounded observable candidate features. It does not add another recurrent architecture or search an entire token history.

Six interface checks passed. A bridge check loaded the exact trained original COG checkpoint (3,745,866 parameters), carried its state across two chunks and showed that auxiliary interface loss produces gradients in native parameters and the earlier chunk's carried state. Chunked versus continuous hidden outputs agreed within 9.54e-6 in the recorded CPU test. No optimizer update occurred; random engineering tokens and supplied candidates were used.

This verifies tensor, state and gradient connections only. Observation encoding, candidate construction, the record-operation adapter and a closed-loop training runner are not integrated. Choosing visible candidate identities is also different from learning arbitrary physical addresses. Hard selections have no ordinary gradient through the selected integer; supervised control losses and their credit-assignment limits must remain explicit.

The old COG backbone was not replaced. Its existing chunked associative computation remains present in that bridge check, so this is not evidence that the complete neural architecture now eliminates all token-pair products.

## Next implementation decision

Continue with the eight-probe configuration as an additional candidate while retaining four probes as the lower-access-cost control. Finish the structured-observation adapter and closed-loop runner, and train COG to choose memory operations and actions while carrying state through episodes. Evaluation must then remove gold operation/address/action inputs. Later raw-text evaluation must also remove the supplied semantic directory and event interpretation.

Carry independent-read and pair-comparison COG variants into the proper task study; their language-loss tie does not decide agent memory. Include matched conventional neural baselines when trained agents are compared, plus the exact-store reference to separate controller errors from storage errors. Keep capacity sweeps separate from long-delay tests.

The private Kaggle quota check found free capacity with paid scaling disabled, but no new GPU job was launched: the learned observation/rollout path is not yet ready to provide an interpretable training comparison. Quota availability was not used as a substitute for a completed experiment specification.

## Evidence

Source, final raw session results, capacity/probe sweeps, backend/interface checks and independent audit are included. Preliminary v0/v1 harness outputs are retained as superseded engineering records; final results are under `results/`. Harness corrections added cumulative-budget coverage and fixed the protected-goal type confound before the final audit. These are development checks, not a frozen learned-agent confirmation panel.
