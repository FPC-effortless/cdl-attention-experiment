"""Bounded exact record control for COG memory experiments, not a trained model.

Normal reads/writes inspect at most two hash buckets of fixed associativity.
Supplied identities, authority and completion evidence are oracle fields in
Track A. Their correct inference from raw observations is NOT implemented here.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
from typing import Iterable

import numpy as np


KINDS = {"fact": 0, "goal": 1, "constraint": 2, "pending": 3, "note": 4}
KIND_NAMES = tuple(KINDS)
_MASK64 = (1 << 64) - 1
_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1
_I32_MIN, _I32_MAX = -(1 << 31), (1 << 31) - 1
_MAGIC = b"COGREC01"
_HEADER = struct.Struct("<8sIIII")
_COUNTERS = ("operations", "probes_total", "max_probes", "writes", "duplicates",
             "rejections", "misses", "reads", "occupied")


@dataclass(frozen=True)
class Record:
    owner: tuple[int, int, int]
    payload: tuple[int, ...]
    version: int
    kind: str
    protected: bool
    completed: bool
    generation: int


@dataclass(frozen=True)
class Lookup:
    found: bool
    record: Record | None
    status: str
    probes: int


@dataclass(frozen=True)
class WriteResult:
    status: str
    applied: bool
    record: Record | None
    probes: int


def _integer(value, name, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if not low <= result <= high:
        raise ValueError(f"{name} outside supported integer range")
    return result


def _flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be boolean")
    return bool(value)


def _owner(value):
    try:
        namespace, entity, field = value
    except (TypeError, ValueError):
        raise ValueError("owner must contain namespace, entity and field") from None
    return (_integer(namespace, "namespace", _I64_MIN, _I64_MAX),
            _integer(entity, "entity", _I64_MIN, _I64_MAX),
            _integer(field, "field", _I32_MIN, _I32_MAX))


def _mix64(value):
    value = (value + 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _dtype(width):
    return np.dtype([("namespace", "<i8"), ("entity", "<i8"), ("field", "<i4"),
                     ("version", "<i8"), ("payload", "<i8", (width,)),
                     ("valid", "u1"), ("protected", "u1"), ("kind", "u1"),
                     ("completed", "u1"), ("generation", "<u8")], align=False)


class RecordStore:
    """Fixed array, exact tags, two hash buckets, no eviction or hidden index.

    A mutation requires authorized=True. An existing protected record additionally
    requires supersede=True. Goal and constraint records are always protected.
    All flags are supplied evidence in this mechanism test, not access-control
    authentication or a learned judgment. Same-version identical requests are
    idempotent no-ops; stale or conflicting versions never modify payload rows.
    """

    def __init__(self, slots=128, ways=2, payload_width=4):
        self.slots = _integer(slots, "slots", 1, (1 << 32) - 1)
        self.ways = _integer(ways, "ways", 1, self.slots)
        self.payload_width = _integer(payload_width, "payload_width", 1, 65535)
        if self.slots % self.ways:
            raise ValueError("slots must be divisible by ways")
        self._rows = np.zeros(self.slots, dtype=_dtype(self.payload_width))
        self._counts = np.zeros(len(_COUNTERS), dtype="<u8")

    def candidate_slots(self, owner) -> tuple[int, ...]:
        """Diagnostic routing function. It reads no record and changes no stats."""
        namespace, entity, field = _owner(owner)
        key = _mix64(namespace & _MASK64)
        key = _mix64(key ^ (entity & _MASK64))
        key = _mix64(key ^ (field & _MASK64))
        buckets = self.slots // self.ways
        first = _mix64(key ^ 0xA0761D6478BD642F) % buckets
        second = _mix64(key ^ 0xE7037ED1A0B428DB) % buckets
        result = tuple(first * self.ways + offset for offset in range(self.ways))
        if second != first:
            result += tuple(second * self.ways + offset for offset in range(self.ways))
        return result

    def _count(self, name, amount=1):
        index = _COUNTERS.index(name)
        # Saturating fixed-width instrumentation does not grow with history.
        self._counts[index] = min(_MASK64, int(self._counts[index]) + amount)

    def _locate(self, owner):
        found = empty = None
        candidates = self.candidate_slots(owner)
        # Do not stop at an empty candidate: the key may live in the other bucket.
        for slot in candidates:
            row = self._rows[slot]
            if not row["valid"]:
                if empty is None:
                    empty = slot
            elif (int(row["namespace"]), int(row["entity"]), int(row["field"])) == owner:
                found = slot
        probes = len(candidates)
        self._count("operations")
        self._count("probes_total", probes)
        self._counts[2] = max(int(self._counts[2]), probes)
        return found, empty, probes

    def _record(self, slot):
        if slot is None:
            return None
        row = self._rows[slot]
        return Record((int(row["namespace"]), int(row["entity"]), int(row["field"])),
                      tuple(int(x) for x in row["payload"]), int(row["version"]),
                      KIND_NAMES[int(row["kind"])], bool(row["protected"]),
                      bool(row["completed"]), int(row["generation"]))

    def _reject(self, status, slot, probes):
        self._count("duplicates" if status == "duplicate" else "rejections")
        return WriteResult(status, False, self._record(slot), probes)

    def _payload(self, value: Iterable[int]):
        try:
            values = tuple(value)
        except TypeError:
            raise ValueError("payload must be an integer sequence") from None
        if len(values) != self.payload_width:
            raise ValueError("payload width differs from configured width")
        return tuple(_integer(x, "payload", _I64_MIN, _I64_MAX) for x in values)

    def get(self, owner):
        owner = _owner(owner)
        slot, _, probes = self._locate(owner)
        self._count("reads")
        if slot is None:
            self._count("misses")
        return Lookup(slot is not None, self._record(slot),
                      "found" if slot is not None else "missing", probes)

    def upsert(self, owner, payload, version, kind="fact", protected=None,
               authorized=False, supersede=False):
        owner = _owner(owner)
        payload = self._payload(payload)
        version = _integer(version, "version", 0, _I64_MAX)
        if not isinstance(kind, str) or kind not in KINDS:
            raise ValueError("unsupported record kind")
        authorized = _flag(authorized, "authorized")
        supersede = _flag(supersede, "supersede")
        if protected is not None:
            protected = _flag(protected, "protected")
        if kind in ("goal", "constraint") and protected is False:
            raise ValueError("goal/constraint records cannot be unprotected")
        slot, empty, probes = self._locate(owner)
        old = self._record(slot)
        desired_protection = (kind in ("goal", "constraint") or
                              (old.protected if old is not None and protected is None
                               else bool(protected)))
        if old is not None:
            if version < old.version:
                return self._reject("stale", slot, probes)
            if version == old.version:
                same = (payload == old.payload and kind == old.kind
                        and desired_protection == old.protected and not old.completed)
                return self._reject("duplicate" if same else "conflict", slot, probes)
            if kind != old.kind:
                return self._reject("kind_mismatch", slot, probes)
        if not authorized:
            return self._reject("unauthorized", slot, probes)
        if old is not None and old.protected and not supersede:
            return self._reject("protected", slot, probes)
        if slot is None:
            if empty is None:
                status = "capacity" if int(self._counts[8]) == self.slots else "collision_full"
                return self._reject(status, None, probes)
            slot = empty
        if old is not None and old.generation == _MASK64:
            return self._reject("generation_exhausted", slot, probes)
        # All semantic validation precedes row mutation. Build one replacement row.
        row = np.zeros((), dtype=self._rows.dtype)
        row["namespace"], row["entity"], row["field"] = owner
        row["version"] = version
        row["payload"] = payload
        row["valid"], row["protected"], row["kind"] = 1, desired_protection, KINDS[kind]
        row["generation"] = 1 if old is None else old.generation + 1
        self._rows[slot] = row
        self._count("writes")
        if old is None:
            self._count("occupied")
        return WriteResult("inserted" if old is None else "updated", True,
                           self._record(slot), probes)

    def complete(self, owner, version, evidence=False, authorized=False, supersede=False):
        owner = _owner(owner)
        version = _integer(version, "version", 0, _I64_MAX)
        evidence = _flag(evidence, "evidence")
        authorized = _flag(authorized, "authorized")
        supersede = _flag(supersede, "supersede")
        slot, _, probes = self._locate(owner)
        old = self._record(slot)
        if old is None:
            return self._reject("missing", None, probes)
        if old.kind != "pending":
            return self._reject("wrong_kind", slot, probes)
        if version < old.version:
            return self._reject("stale", slot, probes)
        if not evidence:
            return self._reject("missing_evidence", slot, probes)
        if version == old.version:
            return self._reject("duplicate" if old.completed else "conflict", slot, probes)
        if not authorized:
            return self._reject("unauthorized", slot, probes)
        if old.protected and not supersede:
            return self._reject("protected", slot, probes)
        if old.generation == _MASK64:
            return self._reject("generation_exhausted", slot, probes)
        row = self._rows[slot].copy()
        row["completed"], row["version"], row["generation"] = 1, version, old.generation + 1
        self._rows[slot] = row
        self._count("writes")
        return WriteResult("completed", True, self._record(slot), probes)

    @property
    def stats(self):
        result = {name: int(self._counts[i]) for i, name in enumerate(_COUNTERS)}
        result.update(state_bytes=int(self._rows.nbytes + self._counts.nbytes),
                      record_bytes=self._rows.dtype.itemsize,
                      serialized_bytes=_HEADER.size + self._rows.nbytes + self._counts.nbytes + 32,
                      probe_bound=min(self.slots, 2 * self.ways),
                      counter_saturated=bool(np.any(self._counts == _MASK64)))
        return result

    def snapshot(self):
        body = (_HEADER.pack(_MAGIC, self.slots, self.ways, self.payload_width, len(_COUNTERS))
                + self._rows.tobytes(order="C") + self._counts.tobytes(order="C"))
        return body + hashlib.sha256(body).digest()

    @classmethod
    def restore(cls, blob):
        """Validate a complete snapshot before allocating/publishing restored state.

        Full-state validation here is deliberate; ordinary gets/writes do not scan
        the table. The digest detects accidental corruption, not hostile forgery.
        """
        if not isinstance(blob, bytes) or len(blob) < _HEADER.size + 32:
            raise ValueError("invalid snapshot bytes")
        body, digest = blob[:-32], blob[-32:]
        if hashlib.sha256(body).digest() != digest:
            raise ValueError("snapshot checksum mismatch")
        magic, slots, ways, width, count = _HEADER.unpack_from(body)
        if (magic != _MAGIC or slots < 1 or ways < 1 or ways > slots or slots % ways
                or width < 1 or width > 65535 or count != len(_COUNTERS)):
            raise ValueError("snapshot configuration invalid")
        dtype = _dtype(width)
        expected = _HEADER.size + slots * dtype.itemsize + count * 8
        if len(body) != expected:
            raise ValueError("snapshot size mismatch")
        rows = np.frombuffer(body, dtype=dtype, count=slots, offset=_HEADER.size)
        counts = np.frombuffer(body, dtype="<u8", count=count,
                               offset=_HEADER.size + slots * dtype.itemsize)
        for flag in ("valid", "protected", "completed"):
            if np.any(rows[flag] > 1):
                raise ValueError("invalid snapshot flag")
        valid = rows["valid"].astype(bool)
        if (np.any(rows["kind"][valid] >= len(KINDS)) or np.any(rows["version"][valid] < 0)
                or np.any(rows["generation"][valid] == 0)
                or int(valid.sum()) != int(counts[8])
                or int(counts[2]) > min(slots, 2 * ways)):
            raise ValueError("invalid snapshot record metadata")
        if np.any(rows["completed"][valid] & (rows["kind"][valid] != KINDS["pending"])):
            raise ValueError("only pending records can be complete")
        goals = valid & ((rows["kind"] == KINDS["goal"]) | (rows["kind"] == KINDS["constraint"]))
        if np.any(rows["protected"][goals] != 1):
            raise ValueError("unprotected goal/constraint in snapshot")
        if np.any(rows[~valid].view(np.uint8)):
            raise ValueError("noncanonical invalid row")
        restored = cls(slots, ways, width)
        seen = set()  # Validation-only temporary set; never retained in the store.
        for slot in np.flatnonzero(valid):
            row = rows[slot]
            owner = (int(row["namespace"]), int(row["entity"]), int(row["field"]))
            if owner in seen or int(slot) not in restored.candidate_slots(owner):
                raise ValueError("duplicate/misrouted snapshot owner")
            seen.add(owner)
        restored._rows[:] = rows
        restored._counts[:] = counts
        return restored
