"""Engineering tests for supplied-identity record semantics; not agent scores."""
from __future__ import annotations

import hashlib
import json
import base64
from dataclasses import asdict
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import time
import unittest

import numpy as np

from records import RecordStore


class RecordTests(unittest.TestCase):
    def test_versions_duplicates_conflict_and_mutation_atomicity(self):
        store = RecordStore(16)
        key = (10, 30, 2)
        self.assertEqual(store.upsert(key, (1, 2, 3, 4), 1).status, "unauthorized")
        self.assertEqual(store.stats["occupied"], 0)
        self.assertEqual(store.upsert(key, (1, 2, 3, 4), 1, authorized=True).status, "inserted")
        previous = store._rows.tobytes()
        for result, wanted in [
            (store.upsert(key, (1, 2, 3, 4), 1), "duplicate"),
            (store.upsert(key, (7, 2, 3, 4), 1, authorized=True), "conflict"),
            (store.upsert(key, (7, 2, 3, 4), 0, authorized=True), "stale"),
            (store.upsert(key, (7, 2, 3, 4), 2), "unauthorized"),
            (store.upsert(key, (7, 2, 3, 4), 2, kind="pending", authorized=True), "kind_mismatch"),
        ]:
            self.assertEqual(result.status, wanted)
            self.assertFalse(result.applied)
            self.assertEqual(store._rows.tobytes(), previous)
        result = store.upsert(key, (7, 2, 3, 4), 2, authorized=True)
        self.assertTrue(result.applied)
        self.assertEqual(result.record.payload, (7, 2, 3, 4))
        self.assertEqual(result.record.generation, 2)

    def test_goal_requires_explicit_superseding_authority(self):
        store = RecordStore(16)
        key = (1, 2, 3)
        result = store.upsert(key, (4, 0, 0, 0), 1, kind="goal", authorized=True)
        self.assertTrue(result.record.protected)
        self.assertEqual(store.upsert(key, (5, 0, 0, 0), 2, kind="goal", authorized=True).status,
                         "protected")
        self.assertEqual(store.get(key).record.payload, (4, 0, 0, 0))
        result = store.upsert(key, (5, 0, 0, 0), 2, kind="goal", authorized=True, supersede=True)
        self.assertEqual(result.status, "updated")
        self.assertTrue(result.record.protected)
        snapshot = store.snapshot()
        with self.assertRaises(ValueError):
            store.upsert(key, (6, 0, 0, 0), 3, kind="goal", protected=False,
                         authorized=True, supersede=True)
        self.assertEqual(store.snapshot(), snapshot)

    def test_completion_evidence_idempotence_and_reopen(self):
        store = RecordStore(16)
        key = (8, 4, 2)
        store.upsert(key, (12, 2, 3, 4), 1, kind="pending", authorized=True)
        self.assertEqual(store.complete(key, 2, authorized=True).status, "missing_evidence")
        self.assertFalse(store.get(key).record.completed)
        self.assertEqual(store.complete(key, 2, evidence=True).status, "unauthorized")
        self.assertEqual(store.complete(key, 1, evidence=True, authorized=True).status, "conflict")
        result = store.complete(key, 2, evidence=True, authorized=True)
        self.assertTrue(result.record.completed)
        self.assertEqual(result.record.payload, (12, 2, 3, 4))
        rows = store._rows.tobytes()
        self.assertEqual(store.complete(key, 2, evidence=True).status, "duplicate")
        self.assertEqual(rows, store._rows.tobytes())
        self.assertEqual(store.complete(key, 1, evidence=True, authorized=True).status, "stale")
        self.assertEqual(store.upsert(key, (12, 2, 3, 4), 3, kind="pending", authorized=True).status,
                         "updated")
        self.assertFalse(store.get(key).record.completed)
        self.assertEqual(store.complete((9, 4, 2), 4, evidence=True, authorized=True).status, "missing")
        store.upsert((10, 4, 2), (0, 0, 0, 0), 1, authorized=True)
        self.assertEqual(store.complete((10, 4, 2), 2, evidence=True, authorized=True).status,
                         "wrong_kind")

    def test_owner_tags_and_candidate_capacity(self):
        store = RecordStore(16, ways=2)
        groups = {}
        chosen = None
        for entity in range(10000):
            key = (7, entity, 9)
            slots = store.candidate_slots(key)
            keys = groups.setdefault(slots, [])
            keys.append(key)
            if len(keys) > len(slots):
                chosen = slots, keys
                break
        self.assertIsNotNone(chosen)
        slots, keys = chosen
        for index, key in enumerate(keys[:-1]):
            result = store.upsert(key, (index, 0, 0, 0), 1, authorized=True)
            self.assertTrue(result.applied)
        rows = store._rows.tobytes()
        result = store.upsert(keys[-1], (99, 0, 0, 0), 1, authorized=True)
        self.assertEqual(result.status, "collision_full")
        self.assertEqual(store._rows.tobytes(), rows)
        self.assertFalse(store.get(keys[-1]).found)
        for index, key in enumerate(keys[:-1]):
            self.assertEqual(store.get(key).record.payload, (index, 0, 0, 0))
        self.assertLessEqual(store.stats["max_probes"], 4)
        self.assertLess(store.stats["occupied"], store.slots)

    def test_full_capacity_is_explicit_and_never_evicts(self):
        store = RecordStore(2, ways=2)
        keys = [(0, i, 0) for i in range(3)]
        for key in keys[:2]:
            self.assertTrue(store.upsert(key, (key[1], 0, 0, 0), 1, authorized=True).applied)
        rows = store._rows.tobytes()
        self.assertEqual(store.upsert(keys[2], (2, 0, 0, 0), 1, authorized=True).status, "capacity")
        self.assertEqual(store._rows.tobytes(), rows)
        self.assertFalse(store.get(keys[2]).found)

    def test_schema_rejections_leave_all_state_unchanged(self):
        store = RecordStore(16)
        snapshot = store.snapshot()
        requests = [
            lambda: store.get((True, 2, 3)),
            lambda: store.get((1, 2, 2**31)),
            lambda: store.upsert((1, 2, 3), (0, 0, 0, 2**63), 1, authorized=True),
            lambda: store.upsert((1, 2, 3), (0, 0, 0, 0), -1, authorized=True),
            lambda: store.upsert((1, 2, 3), (0, 0, 0, 0), 1, authorized=1),
            lambda: store.complete((1, 2, 3), 2, evidence="yes", authorized=True),
        ]
        for request in requests:
            with self.assertRaises(ValueError):
                request()
            self.assertEqual(snapshot, store.snapshot())

    def test_deterministic_snapshot_restore_and_corruption(self):
        store = RecordStore(32)
        for i in range(12):
            store.upsert((5, i, 2), (i, -i, 0, 1), 1, kind="pending", authorized=True)
        store.complete((5, 0, 2), 2, evidence=True, authorized=True)
        snapshot = store.snapshot()
        restored = RecordStore.restore(snapshot)
        self.assertEqual(snapshot, restored.snapshot())
        self.assertEqual(store.stats, restored.stats)
        for i in range(12):
            self.assertEqual(store.get((5, i, 2)), restored.get((5, i, 2)))
        self.assertEqual(store.snapshot(), restored.snapshot())
        broken = bytearray(snapshot)
        broken[40] ^= 1
        for invalid in (bytes(broken), snapshot[:-1], b"", b"bad"):
            with self.assertRaises(ValueError):
                RecordStore.restore(invalid)
        # A valid digest cannot disguise unsupported header/schema semantics.
        body = bytearray(snapshot[:-32])
        struct.pack_into("<I", body, 12, 0)  # associativity ways
        with self.assertRaises(ValueError):
            RecordStore.restore(bytes(body) + hashlib.sha256(body).digest())

    def test_storage_and_probe_bounds_do_not_grow_with_history(self):
        store = RecordStore(64)
        initial_bytes = store.stats["state_bytes"]
        initial_serialized = len(store.snapshot())
        for i in range(4096):
            key = (4, i % 16, 1)
            store.upsert(key, (i, 0, 0, 0), i + 1, authorized=True)
            store.get(key)
            if i % 137 == 0:
                store = RecordStore.restore(store.snapshot())
        self.assertEqual(store.stats["state_bytes"], initial_bytes)
        self.assertEqual(len(store.snapshot()), initial_serialized)
        self.assertLessEqual(store.stats["max_probes"], 4)
        self.assertEqual(store.stats["operations"], 8192)

    def test_fresh_process_restore_and_continuation(self):
        store = RecordStore(32)
        store.upsert((12, 1, 0), (4, 0, 0, 0), 1, kind="goal", authorized=True)
        store.upsert((12, 2, 0), (7, 0, 0, 0), 1, kind="pending", authorized=True)
        initial = store.snapshot()
        commands = [
            ("get", {"owner": [12, 1, 0]}),
            ("upsert", {"owner": [12, 1, 0], "payload": [5, 0, 0, 0], "version": 2,
                        "kind": "goal", "authorized": True, "supersede": True}),
            ("complete", {"owner": [12, 2, 0], "version": 2,
                          "evidence": True, "authorized": True}),
            ("complete", {"owner": [12, 2, 0], "version": 2, "evidence": True}),
            ("upsert", {"owner": [12, 9, 0], "payload": [9, 0, 0, 0], "version": 1}),
            ("get", {"owner": [12, 2, 0]}),
        ]
        expected_results = [asdict(getattr(store, method)(**kwargs)) for method, kwargs in commands]
        program = """import base64,json,sys
from dataclasses import asdict
from records import RecordStore
request=json.loads(sys.stdin.read())
store=RecordStore.restore(base64.b64decode(request['snapshot']))
results=[asdict(getattr(store,method)(**kwargs)) for method,kwargs in request['commands']]
print(json.dumps({'results':results,'snapshot':base64.b64encode(store.snapshot()).decode()}))
"""
        request = {"snapshot": base64.b64encode(initial).decode(), "commands": commands}
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = "97"
        completed = subprocess.run([sys.executable, "-c", program],
                                   input=json.dumps(request), text=True, capture_output=True,
                                   cwd=Path(__file__).parent, env=environment, check=True, timeout=30)
        observed = json.loads(completed.stdout)
        self.assertEqual(observed["results"], json.loads(json.dumps(expected_results)))
        self.assertEqual(base64.b64decode(observed["snapshot"]), store.snapshot())

    def test_fixed_seed_exact_fact_control_on_ten_thousand_operations(self):
        store = RecordStore(64)
        oracle = {}
        rng = random.Random(5005)
        for step in range(10000):
            key = (rng.randrange(3), rng.randrange(50), rng.randrange(4))
            old = oracle.get(key)
            if rng.random() < .35:
                result = store.get(key)
                self.assertEqual(result.found, old is not None)
                if old is not None:
                    self.assertEqual((result.record.version, result.record.payload), old)
                continue
            version = rng.randrange(8)
            payload = tuple(rng.randrange(-10, 10) for _ in range(4))
            authorized = rng.random() < .8
            before = store._rows.tobytes()
            result = store.upsert(key, payload, version, authorized=authorized)
            if old is not None and version < old[0]:
                self.assertEqual(result.status, "stale")
            elif old is not None and version == old[0]:
                self.assertEqual(result.status, "duplicate" if payload == old[1] else "conflict")
            elif not authorized:
                self.assertEqual(result.status, "unauthorized")
            elif result.applied:
                oracle[key] = (version, payload)
            else:
                self.assertIn(result.status, ("capacity", "collision_full"))
            if not result.applied:
                self.assertEqual(store._rows.tobytes(), before)
            self.assertLessEqual(result.probes, 4)
            if step % 389 == 0:
                store = RecordStore.restore(store.snapshot())
        for key, wanted in oracle.items():
            got = store.get(key).record
            self.assertEqual((got.version, got.payload), wanted)


if __name__ == "__main__":
    start = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RecordTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {"status": "passed" if result.wasSuccessful() else "failed",
              "test_methods": result.testsRun, "random_operations": 10000,
              "long_history_updates": 4096, "long_history_lookups": 4096,
              "snapshot_restore_tested": True, "max_candidate_probes": 4,
              "fresh_process_continuation_cases": 1,
              "numpy": np.__version__, "seconds": time.perf_counter() - start,
              "training_updates": 0, "learned_routing": False,
              "agent_task_evaluation": False,
              "default_store_bytes": RecordStore().stats}
    Path(__file__).with_name("records_checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
