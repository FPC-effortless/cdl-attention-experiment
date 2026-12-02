# Bounded indexed record control

`records.py` is an exact, supplied-identity **Track A engineering control** for the agent-memory study. It adds record ownership, versions, protected goals and pending-action completion rules to a fixed memory table. It is not a trained COG layer, a learned router, or evidence that a model understands raw observations. It has not replaced the COG-040 checkpoint's memory.

The controller must supply the exact `(namespace, entity, field)` identity, fixed-width integer payload, operation, source version, authority flag and completion-evidence flag. These are oracle fields in Track A. Correctly inferring them is part of a later learned-interface/end-to-end evaluation. In particular, `authorized=True`, `supersede=True` and `evidence=True` are semantic inputs, not authentication or verification of a real external tool result.

## Addressing and fixed state

Each record has an exact signed-int64 namespace, signed-int64 entity and signed-int32 field. A deterministic 64-bit mixing function computes two bucket indices. Each bucket has `ways` fixed locations. A normal lookup or mutation checks at most `min(slots, 2*ways)` candidate owner tags, including duplicate-bucket deduplication. A lookup checks all its candidates rather than stopping at an empty slot, because an existing owner can occupy the second bucket.

There is no full-table scan in `get`, `upsert` or `complete`, no history-sized token comparison, no slot softmax, and no retained dictionary mapping owners to addresses. The returned records/results are immutable snapshots. Equal hash buckets do not make two identities equal: full owner tags must match. A hash collision can cause refusal, but cannot legitimately return the other owner's record.

Insertion takes the first empty candidate. There is no eviction. `collision_full` means the candidate locations are full while other table locations may remain unused; `capacity` means the whole table is occupied. Refusal never changes payload rows. This bounded-probe choice trades utilization for a fixed access bound and must not be presented as perfect storage utilization.

Persistent data are one fixed NumPy structured array and one fixed uint64 counter array. With payload width P, a record uses `40 + 8P` packed bytes: 20 owner bytes, 8 version bytes, 8 generation bytes, 4 validity/protection/kind/completion bytes, and 8P payload bytes. There are nine fixed counters (72 bytes); counters saturate rather than grow. Constructor dimensions are fixed scalar configuration, and the snapshot records them explicitly.

At the default 128 slots and four-int64 payload:

- Payload and record metadata: 9,216 bytes.
- Logical owned arrays including counters: **9,288 bytes**.
- Serialized state including configuration header and digest: **9,344 bytes**.
- Maximum candidate tag probes: **4**.

At 120 slots, logical owned arrays are 8,712 bytes and serialized state is 8,768 bytes. The latter exceeds an 8,736-byte serialized budget; logical and serialized budgets must not be interchanged. Python object overhead, interpreter residency and temporary workspace are not included in array-byte accounting. This is not a GPU memory measurement or a claim of information-capacity equivalence to COG's float matrix.

`snapshot` necessarily reads the whole fixed state. `restore` validates the whole state, using a temporary owner set to detect duplicate identities. That temporary set is discarded; it is not retained as an index. These operations are explicitly different from bounded-probe online reads/writes.

## API

```python
from records import RecordStore

memory = RecordStore(slots=128, ways=2, payload_width=4)
key = (12, 7, 1)
result = memory.upsert(key, (4, 0, 0, 0), version=1,
                       kind="goal", authorized=True)
read = memory.get(key)
assert read.found and read.record.payload == (4, 0, 0, 0)

# A protected goal requires an explicitly authorized superseding event.
result = memory.upsert(key, (5, 0, 0, 0), version=2,
                       kind="goal", authorized=True, supersede=True)

pending = (12, 8, 2)
memory.upsert(pending, (99, 0, 0, 0), version=1,
              kind="pending", authorized=True)
memory.complete(pending, version=2, evidence=True, authorized=True)

snapshot = memory.snapshot()
restored = RecordStore.restore(snapshot)
assert restored.snapshot() == snapshot
```

Kinds are `fact`, `goal`, `constraint`, `pending` and `note`. A record's kind cannot change through a higher-version upsert. Goal and constraint records are always protected. Other record kinds may also be protected. `protected=None` preserves an existing flag and defaults false for a new non-goal record. Explicitly disabling protection on a goal or constraint is invalid input.

All actual mutations require `authorized=True`. Revising an existing protected record also requires `supersede=True`; a generic newer tool observation cannot replace a protected goal merely because it has a higher version. Same-version identical requests are idempotent no-ops and need no authority to avoid mutating state. This does not allow an unauthorized newer update.

An upsert denotes a current, uncompleted record. A higher-version upsert of an existing pending action can therefore reopen it when authorized. `complete` preserves the payload, marks the pending record completed and requires evidence. It never executes an external action. Applying completion evidence is different from trusting a model's claim that a task is done.

Return values:

- `get(owner)` returns `Lookup(found, record, status, probes)`, with `found` or `missing` status.
- `upsert(...)` and `complete(...)` return `WriteResult(status, applied, record, probes)`.
- `Record` contains `owner`, `payload`, `version`, `kind`, `protected`, `completed` and `generation`.
- `.stats` returns a fixed-field diagnostic dictionary without incrementing counters.
- `.candidate_slots(owner)` exposes deterministic routes for engineering diagnosis without reading state or incrementing counters.

## Version and refusal semantics

Input schema and integer ranges are validated before any state or instrumentation mutation. A malformed request raises `ValueError`. Valid requests increment bounded instrumentation even if refused; refusal atomicity means payload/record rows stay unchanged, not that observation counters are frozen.

Upsert precedence is: stale version; same-version duplicate/conflict; kind mismatch; unauthorized source; protected-record permission; candidate/global capacity; generation exhaustion; successful insert/update. Same-version equality includes kind, payload, protection and the uncompleted status of an upsert.

Completion precedence is: missing record; wrong kind; stale version; missing evidence; same-version duplicate/conflict; unauthorized source; protected-record permission; generation exhaustion; successful completion. Same-version completion is a duplicate only if the record is already completed and evidence was supplied. A same-version attempt to complete an unfinished action conflicts with its existing version.

Statuses are `inserted`, `updated`, `completed`, `duplicate`, `stale`, `conflict`, `unauthorized`, `protected`, `kind_mismatch`, `capacity`, `collision_full`, `generation_exhausted`, `missing`, `wrong_kind`, and `missing_evidence`, as applicable to each operation. A refusal may include the existing immutable record for debugging; this is not a security isolation API.

Versions are nonnegative int64. Generation is a per-record uint64 mutation count, not a guarantee of freshness from an external source. It advances on accepted changes, including completion. It is not used as a graph pointer in this implementation. Exhaustion refuses a new mutation. No delete/reuse or graph-link traversal is implemented.

## Snapshot and recovery

Snapshots contain an explicit little-endian format/version marker, dimensions, packed rows, fixed counters, and SHA-256 digest. They have a fixed byte count for a chosen configuration. Restore checks the digest, shape/size, flags, versions, kinds, goal protection, occupancy, duplicate owners and correct hash placement before publishing the restored state. Invalid rows must have canonical zero bytes. A valid snapshot roundtrips byte-for-byte, including instrumentation.

The digest detects accidental corruption; it does not authenticate a hostile sender who can replace both bytes and digest. No cryptographic authority is inferred from snapshot validity.

## Executed engineering checks

Run `python records_tests.py`. The saved `records_checks.json` and `.log` record the actual runtime and outcomes.

Ten test methods passed, including:

- Explicit stale, same-version conflict, duplicate and unauthorized mutation cases.
- Protected-goal supersession and completion-evidence checks.
- Deliberately colliding owners and full-capacity refusal without eviction or wrong-owner reads.
- Invalid input and corrupted snapshot rejection.
- 4,096 updates plus 4,096 reads with repeated restoration and constant state size.
- 10,000 fixed-seed reads/writes checked against an independent accepted-fact oracle, including rejection nonmutation.
- A real fresh Python process restored a snapshot under a different Python hash seed and continued six operations. Its returned records and complete final snapshot matched uninterrupted execution byte-for-byte.

The fresh-process test verifies this record backend's continuation semantics. It does not constitute a full closed-loop agent restart benchmark. These checks use supplied identities and policy flags, perform zero training updates, and are not learned-agent success rates.
