"""Local launch-protocol checks only: no CUDA execution, fitting or submission."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent
sys.path.insert(0, str(STUDY))
import gpu_benchmark as benchmark


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    schedule = json.loads((STUDY/'SCHEDULE.json').read_text())
    workloads = schedule['workloads']
    assert len(workloads) == 6
    ids = [group['id'] for group in workloads]
    assert len(set(ids)) == 6
    expected = {(b, t, 'inference_prefill') for b in (1, 16) for t in (128, 512)}
    expected |= {(b, 128, 'decode_128_carried_steps') for b in (1, 16)}
    assert {(g['batch'], g['events'], g['mode']) for g in workloads} == expected
    all_orders = []
    for group in workloads:
        assert len(group['rounds']) == 8
        for phase, count in (('warmup', 3), ('recorded', 5)):
            rows = [r for r in group['rounds'] if r['phase'] == phase]
            assert [r['round'] for r in rows] == list(range(count))
            assert all(set(r['order']) == set(benchmark.METHODS) and len(r['order']) == 3 for r in rows)
            all_orders.extend(tuple(r['order']) for r in rows)
    assert len(set(all_orders)) == 6
    fixture_checks = []
    native = benchmark.load(benchmark.NATIVE, benchmark.NATIVE_SHA, 'cog009_native_engineering').delta
    serial = benchmark.load(benchmark.SERIAL, benchmark.SERIAL_SHA, 'cog009_serial_engineering').serial_delta
    with torch.inference_mode():
        for batch in (1, 16):
            inputs = benchmark.fixture(batch, 17, torch.device('cpu'), 90500+batch)
            original = tuple(x.clone() for x in inputs)
            events = benchmark.prepare_events(inputs)
            assert len(events) == 17 and all(x.is_contiguous() for event in events for x in event)
            reference, final = native(*inputs)
            for name, fn in (('native', native), ('serial', serial)):
                actual, state = benchmark.execute(fn, inputs, 'decode_128_carried_steps', events, collect=True)
                torch.testing.assert_close(actual, reference, rtol=5e-4, atol=5e-4)
                torch.testing.assert_close(state, final, rtol=5e-4, atol=5e-4)
                last, last_state = benchmark.execute(fn, inputs, 'decode_128_carried_steps', events, collect=False)
                torch.testing.assert_close(last, actual[:, -1:], rtol=0, atol=0)
                torch.testing.assert_close(last_state, state, rtol=0, atol=0)
                fixture_checks.append(dict(batch=batch, method=name, events=17,
                                           output_max_abs=benchmark.difference(actual, reference),
                                           state_max_abs=benchmark.difference(state, final)))
            for now, before in zip(inputs, original):
                torch.testing.assert_close(now, before, rtol=0, atol=0)
    # Verify the exact packaged bytes without executing the GPU driver.
    build = json.loads((HERE/'BUILD_RECEIPT.json').read_text())
    assert sha(HERE/'run.py') == build['run_sha256']
    assert sha(HERE/'kernel-metadata.json') == build['metadata_sha256']
    for name, digest in build['source_files'].items():
        assert sha(ROOT/name) == digest
    import ast
    syntax = ast.parse((HERE/'run.py').read_text())
    constants = {node.targets[0].id:ast.literal_eval(node.value)
                 for node in syntax.body if isinstance(node, ast.Assign)
                 and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id in ('PAYLOAD', 'DIGEST')}
    raw = base64.b64decode(constants['PAYLOAD'])
    assert hashlib.sha256(raw).hexdigest() == constants['DIGEST'] == build['payload_sha256']
    payload = json.loads(gzip.decompress(raw))
    assert set(payload) == set(build['payload_files'])
    for name, contents in payload.items():
        assert hashlib.sha256(contents.encode()).hexdigest() == build['payload_files'][name]
        if name.endswith('.py'):
            compile(contents, name, 'exec')
    metadata = json.loads((HERE/'kernel-metadata.json').read_text())
    assert metadata['is_private'] and metadata['enable_gpu'] and not metadata['enable_internet']
    assert not any(metadata[name] for name in ('dataset_sources', 'kernel_sources', 'competition_sources', 'model_sources'))
    result = dict(passed=True, schedule_groups=6, expected_cells=18,
                  warmup_and_recorded_trials=144, distinct_method_orders=len(set(all_orders)),
                  fixture_mechanics_checks=fixture_checks, packaged_files=len(payload),
                  run_sha256=build['run_sha256'], payload_sha256=build['payload_sha256'],
                  metadata_sha256=build['metadata_sha256'],
                  cuda_execution=False, scientific_fits=0, optimizer_updates=0, submission=False,
                  scope='CPU fixture/control-flow and packaged-byte checks; no CUDA correctness/performance result')
    (HERE/'ENGINEERING_CHECKS.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
