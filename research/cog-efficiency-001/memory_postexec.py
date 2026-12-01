"""A1: repeat only process-memory cases using post-exec /proc/self/status."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import benchmark as b


def proc_memory():
    result = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmHWM:', 'VmRSS:')):
            key, value, unit = line.split()
            if unit != 'kB':
                raise ValueError('Unexpected proc memory unit')
            result[key[:-1] + '_bytes'] = int(value) * 1024
    if set(result) != {'VmHWM_bytes', 'VmRSS_bytes'}:
        raise ValueError('Post-exec memory counter unavailable')
    return result


def worker(a, p):
    provenance = json.loads((a.results / 'provenance.json').read_text())[f'{a.arm}-{a.seed}']
    stages = {'before_model_load': proc_memory()}
    model = b.load_model(a.artifacts / f'nano-{a.arm}-{a.seed}', provenance)
    stages['after_model_load'] = proc_memory()
    valid = b.np.memmap(a.data / 'valid.bin', mode='r', dtype='<u2')
    ids = b.prompt(valid, a.seed, a.context, p['decode_tokens'])
    with b.torch.inference_mode():
        z, state = model(ids[:, :a.context], carry=True)
        stages['after_prefill'] = proc_memory()
        prefill = b.storage_stats(state)
        del z
        z, state = model(ids[:, a.context:a.context + 1], state, carry=True)
        stages['after_one_decode'] = proc_memory()
        decoded = b.storage_stats(state)
        del z
        with tempfile.TemporaryDirectory() as td:
            persisted = b.persistence(model, state, ids[:, a.context + 1:a.context + 9], td)
        stages['after_persistence'] = proc_memory()
    b.write_json(a.out, {
        'arm': a.arm, 'seed': a.seed, 'context': a.context, 'status': 'complete',
        'stages': stages,
        'postexec_peak_rss_bytes': stages['after_persistence']['VmHWM_bytes'],
        'postexec_rss_before_model_bytes': stages['before_model_load']['VmRSS_bytes'],
        'state_after_prefill': prefill, 'state_after_one_decode': decoded,
        'persistence': persisted,
        'scope': 'OS-reported approximate post-exec process peak; includes imports, checkpoint/model loading, inference and persistence, excludes inherited pre-exec image high-water mark.'})


def run(a, p):
    completion = json.loads((a.results / 'completion.json').read_text())
    for name, expected in completion['harness_sha256'].items():
        if b.sha(b.HERE / name) != expected:
            raise ValueError('Frozen timing harness changed: ' + name)
    timing_hash = b.sha(a.results / 'timings.jsonl')
    hashes = b.corpus_hashes(a.data)
    for arm in p['arms']:
        for seed in p['seeds']:
            b.verify_checkpoint(a.artifacts / f'nano-{arm}-{seed}', hashes)
    output = a.results / 'memory_postexec'
    output.mkdir(exist_ok=False)
    rows = []
    for seed in p['seeds']:
        for context in p['contexts']:
            for arm in p['arms']:
                dest = output / f'{arm}-{seed}-{context}.json'
                cmd = [sys.executable, str(Path(__file__).resolve()), '--worker',
                       '--artifacts', str(a.artifacts), '--data', str(a.data),
                       '--results', str(a.results), '--out', str(dest),
                       '--arm', arm, '--seed', str(seed), '--context', str(context)]
                try:
                    result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                    if result.returncode:
                        raise RuntimeError(result.stderr[-4000:])
                    row = json.loads(dest.read_text())
                except (subprocess.TimeoutExpired, RuntimeError) as exc:
                    row = {'arm': arm, 'seed': seed, 'context': context, 'status': 'failed', 'error': str(exc)}
                rows.append(row)
            print(json.dumps({'memory_A1_seed': seed, 'context': context, 'completed': len(rows)}), flush=True)
    if b.sha(a.results / 'timings.jsonl') != timing_hash:
        raise ValueError('Frozen timing evidence changed')
    b.write_json(a.results / 'memory_postexec.json', {
        'amendment': 'A1', 'method': 'Linux /proc/self/status VmHWM and VmRSS in a new exec per cell',
        'original_ru_maxrss_status': 'Invalid for architectural RAM comparison: inherited pre-exec high-water mark observed in every original case.',
        'source_sha256': b.sha(Path(__file__)), 'timings_sha256_unchanged': timing_hash,
        'complete': all(r['status'] == 'complete' for r in rows), 'rows': rows})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for name in ['artifacts', 'data', 'results']:
        ap.add_argument('--' + name, type=Path, required=True)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--worker', action='store_true')
    ap.add_argument('--arm')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--context', type=int)
    a = ap.parse_args()
    a.artifacts, a.data, a.results = a.artifacts.resolve(), a.data.resolve(), a.results.resolve()
    p = json.loads((a.results / 'protocol.json').read_text())
    b.configure(p)
    worker(a, p) if a.worker else run(a, p)
