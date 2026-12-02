# Learned interface for native COG indexed memory

**Status:** trainable interface heads and engineering checks are implemented. No fit, learned routing accuracy, neural-agent benchmark or GPU job has run. The record backend and the TrackA oracle controller are not evidence that COG learned to remember or stay on task.

## Which learning question comes first

The first useful TrackB question is: given structured observations and its own carried task state, can COG choose the correct memory operation, identity, field, payload source and next action? Physical allocation may initially use the same fixed bounded hash/probe rule as the record backend. This separates learned semantic control from the mechanics of locating an already identified record.

Do not train a network to reproduce a cryptographic hash of arbitrary opaque IDs and call failure on unseen IDs a memory failure. Exact opaque-ID hashing is an algorithm, not a meaningful semantic generalization target. Conversely, copying a provided identity into a fixed hash is not learned addressing. These distinctions must remain visible in every result.

Two alternatives remain separate:

| TrackB variant | Learned part | Fixed/provided part | Permitted claim |
|---|---|---|---|
| B1: learned control with deterministic allocation | Operation, which visible identity/field is relevant, payload selection, next action | A bounded observable candidate list, identity copying, exact hash/probe allocation, record guards | Learned operation/semantic selection under a declared structured interface |
| B2: learned physical routing | Read/write address choices and stable cross-observation address consistency, in addition to B1 control | Only declared memory interface and training supervision | Learned physical addressing, if held-out identity and collision tests succeed |

B1 should precede B2 because it supplies a useful failure decomposition. Neither is raw-language TrackC; generating the structured observations or candidates from text cannot be silently supplied by an oracle in C.

## Implemented head and its boundary

`learned_interface.py` implements `IndexedControlHeads`, an MLP that consumes a native COG hidden vector plus fixed-size observable features and candidate features. It emits five categorical heads:

- `operation`: skip, read, upsert, complete or clarify.
- `owner_choice`: one bounded visible candidate identity.
- `field`: a field type from a declared finite schema.
- `payload_choice`: one visible candidate payload to copy exactly.
- `action`: start, wait, skip, decline, done or clarify, matching the current simulator's exact vocabulary. A future retry action would require a versioned schema change, not an implicit mapping from another label.

The head is not a second recurrent architecture. It owns no carried recurrent state; COG supplies that state. Its parameters and intermediate activations still count. Candidate identities are opaque values copied through the selected index, not an embedding class that assumes all IDs were seen during training. Fixed-width payload copying initially supports exact typed fields; it does not demonstrate arbitrary text generation or compression.

The default head has native width64, four identity candidates, eight field classes and four payload candidates. These are explicit interface bounds, not a claim that four candidates always contain the required identity. A missing identity must produce a declared miss/clarification outcome. Candidate ordering should be randomized during training and evaluation so a fixed positional shortcut cannot solve the task.

This default interface adds10,011 parameters. It adds no recurrent state of its own, but the native COG state, record metadata, candidate construction and retained observations must still be counted. Head-only state accounting is not a whole-system memory claim.

Forward computation is a fixed-size MLP and does not compute query/key similarities over history. Greedy evaluation uses hard choices. Observable masks can hide absent candidates; masks must never hide a choice because hidden ground truth says it is wrong. The head has supervised cross-entropy losses, with an explicit ignored label for inapplicable selections. It does not fabricate a differentiable path through an integer store address.

## What the input may contain

Permitted structured observations include tool/user message type, source identity, version or correlation ID actually present in the observation, visible candidate identity tuples, visible payload alternatives, and read results/validity obtained through the evaluated agent's permitted memory operations. A trusted transport can identify the source of a tool callback; it cannot supply whether the whole task is now complete.

Forbidden evaluation inputs include the correct operation, target address, desired selected candidate, hidden latest version, gold pending-action set, correct next action, the oracle controller's task summary, and an accumulated replay transcript outside the state budget. Training labels can supervise these choices, but they must not be concatenated to model inputs.

Do not make all decisions locally obvious. History-dependent cases should require distinguishing two concurrent jobs, associating a late callback with the still-pending obligation, handling a corrected goal, recognizing that a completed prerequisite does not complete the main task, and applying an earlier constraint after many unrelated observations. Include trivial rule baselines; if a local rule solves the chosen distribution, that distribution does not establish a benefit from recurrent memory.

## Native COG integration that is still required

For each real observation, call the audited native feature path with the previous state:

```python
features, carried = hidden(cog, observation_tokens, state=carried)
logits = interface(features[:, -1], observed_features,
                   owner_features, payload_features)
choices = interface.greedy_decisions(logits, observable_masks)
# Resolve the chosen semantic owner/field through the bounded allocation rule,
# execute the chosen operation, and expose its actual receipt to the next step.
```

This snippet is an integration contract, not an executed runner. The observation serializer/tokenizer, candidate builder, output-to-record adapter, action simulator coupling and checkpointed training driver are not yet implemented by this module. The existing TinyStories checkpoints are not already agents trained on this interface.

A limited tensor bridge was executed as an engineering check: the hash-verified trained original003 checkpoint was loaded strictly, two eight-token chunks carried its actual native state, and an auxiliary head loss produced gradients both in native parameters and in the first chunk's carried fast state. Continuous16-token versus two-chunk hidden outputs agreed within the recorded tolerance. There were no optimizer updates. Random finite tokens and supplied candidate features make this a wiring/gradient check, not a task example or learned-memory result. See COG_INTERFACE_BRIDGE_CHECK.json and the six methods in test_learned_interface.py. Reproducing that bridge requires the saved original003 checkpoint and audited reference source at the paths documented in the test.

For a fresh checkout, set `COG005_REFERENCE_DIR` to the directory containing the audited `checkpoint_adapter.py`, `grouped_ffn.py` and `reference/` source tree. Set `COG005_CHECKPOINT` to `original-9401.resume.pt` from the saved Memory Comparison003 trained-checkpoint archive. The required checkpoint SHA-256 is `33b92ca5f740d9f5359af4c2676b26dbd63a42a03920c51a16f6b7ca09f7347f`; the test rejects other bytes. Without these environment variables, the original workspace recovery paths remain the defaults. The reference adapter independently checks its factory source digest.

```bash
COG005_REFERENCE_DIR=/absolute/path/cog-native-sparse-001 \
COG005_CHECKPOINT=/absolute/path/fits/original-9401.resume.pt \
python test_learned_interface.py
```

These overrides locate existing qualified fixtures; they do not disable integrity checks or substitute a different model. The test requires PyTorch and NumPy and records the runtime used.

Using the original COG backbone as a control also retains its current associative recurrence and chunked local token-pair prefill implementation. Adding these heads does not by itself replace that recurrence with the strict indexed operator. A final native indexed build must explicitly bind its memory access path to the audited indexed primitive and be tested separately; the controls must retain their true implementation labels.

## Carried state and delayed credit

Carry native recurrent state, record arrays, validity/owner/version metadata, pending actions and any active-goal handle through every chunk within a task. Reset only at a declared independent session boundary. All these bytes count as state. Do not add a hidden Python dictionary of every past observation to make the controller appear reliable.

`detach_carried_state` is supplied solely as an explicit truncated-backpropagation operation. It preserves forward values while cutting gradient credit to earlier chunks. Record each truncation interval. For example, carrying state through a 32,768-event episode with a 128-event gradient window does not mean the model received end-to-end gradient credit across32,768 events.

For B1, per-event operation/identity/action supervision gives local credit for correct writes and choices even when a later event is beyond the gradient window. This is additional training information and must be identical for comparable models. The eventual learning objective must still include closed-loop session outcome and delayed-action checks. For B2, delayed credit to discrete address choices requires an explicitly declared estimator or address-consistency supervision; an argmax gather has no ordinary routing gradient. A dense straight-through mixture would alter sparse-training compute and cannot be hidden.

Train on self-generated trajectories or a declared mixture with expert trajectories. Report teacher-forced local choice accuracy separately from closed-loop success. Correcting the model's state with oracle actions after each mistake during evaluation would invalidate the agent result.

## Record guards and capability attribution

Deterministic owner/version/protection guards are useful engineering constraints. They are not learned correctness. Report both attempted action validity before guards and actual effects after guards. A model that repeatedly attempts incorrect completion but is blocked by an oracle evidence flag has not learned reliable completion.

The evidence used by a completion guard in TrackB must come from visible, task-correlated observations under a documented rule. A boolean supplied directly from hidden ground truth belongs to TrackA. Any such dependence is a blocker to an end-to-end claim.

## Matched controls and data

Use native COG, the proposed indexed COG build, and a GRU controller with the same observation serializer, candidate interface, record allocator and guard policy to compare controller learning. Add current independent-read and pair-read COG candidates under the same task interface to test whether their ranking changes on continuity tasks. A deterministic rule controller is a ceiling/shortcut detector, with its supplied semantics stated. An attention controller should later join the same interface with its real retained history bytes included.

Separately compare memory mechanisms using the same trained controller and interface, where shapes and semantics permit. Do not attribute a difference to storage if both controller and storage changed without controls. Parameter count, state bytes, supervised labels, observation/action exposure and runtime must be reported separately; no single matching criterion implies all are matched.

Split by underlying task graph and generation seed, not merely surface spelling. Test disjoint IDs and an exact renaming intervention, held-out interleavings, longer delays with fixed occupancy, corrections, duplicate callbacks, capacity pressure and restore boundaries. Paraphrases are a TrackC extension only when a learned text encoder/candidate extractor receives the actual text without supplied semantic labels.

Use a development panel for implementation and hyperparameter choices and freeze the final panel before training. The TrackA simulator's published cases must not silently become fresh final tests for the learned controller.

## Training-job readiness gate

Before any GPU fit, the following must exist and pass:

1. A versioned observation/candidate schema with explicit supplied and inferred fields; a tested adapter from actual simulator outputs.
2. A carried-state COG integration and a matched GRU/control implementation, with complete state-byte accounting.
3. An end-to-end rollout in which model actions, not gold actions, determine subsequent state; fault injections must lower strict session success.
4. A data manifest with disjoint session graphs/seeds and a declared training exposure, optimizer recipe, truncation/credit policy, hardware and wall-time budget.
5. Resume checks preserving model, optimizer, RNG, simulator, record state and episode position; no duplicate external effects.
6. A concrete GPU launch package after these checks, with the training budget matched across arms and no CPU fitting substituted for a GPU experiment.

Those gates are not yet met. This package prepares the interface; it does not authorize or pretend to run a learning campaign. Head engineering checks use random finite fixtures only to verify shapes, supervised gradient flow, masking and graph-cut semantics. They are not an accuracy benchmark.

Primary learned endpoints remain strict session success, false completion, stale-fact use, forgotten obligations, goal drift, controlled abstention and cost per correct session. Language loss is auxiliary.
