"""Matched trained-checkpoint CPU inference; see protocol.json for claim boundaries."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'cog-liquid-001'
sys.path.insert(0, str(SOURCE))
from model import Config, Model, count
from checks import check_model, storage_stats


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def configure(protocol):
    torch.set_num_threads(protocol['threads'])
    torch.set_num_interop_threads(protocol['interop_threads'])
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(protocol['order_seed'])


def metadata():
    cpu = Path('/proc/cpuinfo')
    cpu_text = cpu.read_text() if cpu.exists() else ''
    model = next((x.split(':', 1)[1].strip() for x in cpu_text.splitlines()
                  if x.startswith('model name')), platform.processor())
    return {
        'platform': platform.platform(), 'python': sys.version,
        'torch': str(torch.__version__), 'numpy': np.__version__,
        'cpu_model': model, 'logical_cpus': os.cpu_count(),
        'affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        'torch_threads': torch.get_num_threads(),
        'torch_interop_threads': torch.get_num_interop_threads(),
        'mkldnn_enabled': torch.backends.mkldnn.enabled,
        'torch_config': torch.__config__.show(),
        'clock': vars(time.get_clock_info('perf_counter')),
        'energy_joules': None,
        'energy_reason': 'No calibrated power instrumentation used.',
    }


def corpus_hashes(data):
    return {k: sha(data / f) for k, f in
            [('train', 'train.bin'), ('valid', 'valid.bin'),
             ('tokenizer', 'tokenizer.json'), ('manifest', 'manifest.json')]}


def verify_checkpoint(folder, hashes):
    receipt = json.loads((folder / 'receipt.json').read_text())
    identity = json.loads((folder / 'identity.json').read_text())
    if receipt['identity'] != identity:
        raise ValueError('Receipt/identity mismatch')
    for name, key in [('checkpoint.pt', 'checkpoint_sha256'),
                      ('metrics.jsonl', 'metrics_sha256')]:
        if sha(folder / name) != receipt[key]:
            raise ValueError(f'Integrity failure: {folder.name}/{name}')
    if identity['hashes'] != hashes:
        raise ValueError('Corpus/tokenizer/manifest hash mismatch')
    for name, expected in identity['source'].items():
        if sha(SOURCE / name) != expected:
            raise ValueError(f'Original training source mismatch: {name}')
    if receipt['completed_steps'] != 4150 or receipt['target_tokens'] != 33996800:
        raise ValueError('Incomplete or unmatched training exposure')
    records = [json.loads(x) for x in (folder / 'metrics.jsonl').read_text().splitlines()]
    if len(records) != 4150 or [r['step'] for r in records] != list(range(1, 4151)):
        raise ValueError('Incomplete or non-contiguous training metrics')
    if records[-1]['target_tokens'] != receipt['target_tokens']:
        raise ValueError('Final metric exposure mismatch')
    return {
        'identity': identity, 'checkpoint_sha256': receipt['checkpoint_sha256'],
        'metrics_sha256': receipt['metrics_sha256'],
        'final_valid_nll': records[-1]['valid_nll'],
        'observed_train_seconds': sum(r['train_seconds'] for r in records),
        'training_duration_comparability': 'Different hosted runners; observational, not controlled timing.',
    }


def load_model(folder, provenance):
    ck = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)
    if ck['identity'] != provenance['identity'] or ck['step'] != 4150:
        raise ValueError('Checkpoint identity or step mismatch')
    m = Model(Config(**ck['identity']['config']))
    m.load_state_dict(ck['model'], strict=True)
    if count(m) != ck['identity']['params']:
        raise ValueError('Parameter count mismatch')
    m.eval()
    del ck
    return m


def prompt(valid, seed, context, decode):
    # All arms use exactly the same held-out tokens within each seed block.
    offset = [17, 29, 43].index(seed) * 8192
    a = np.array(valid[offset:offset + context + decode], dtype=np.int64)
    if len(a) != context + decode:
        raise ValueError('Insufficient held-out tokens; no synthetic fallback')
    return torch.from_numpy(a).unsqueeze(0)


def chunk_prefill(m, ids, chunk):
    state = None
    for piece in ids.split(chunk, dim=1):
        logits, state = m(piece, state, carry=True)
    return logits, state


def timed(fn):
    start = time.perf_counter_ns()
    result = fn()
    return result, (time.perf_counter_ns() - start) / 1e6


def quantiles(values):
    a = np.asarray(values, dtype=np.float64)
    return {'n': len(values), 'median': float(np.median(a)),
            'p95': float(np.percentile(a, 95)), 'min': float(a.min()), 'max': float(a.max())}


def persistence(m, state, continuation, directory):
    path = Path(directory) / 'session.pt'
    start = time.perf_counter_ns()
    with path.open('wb') as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    save_ms = (time.perf_counter_ns() - start) / 1e6
    start = time.perf_counter_ns()
    restored = torch.load(path, map_location='cpu', weights_only=True)
    load_ms = (time.perf_counter_ns() - start) / 1e6
    expected, _ = m(continuation, state, carry=True)
    actual, _ = m(continuation, restored, carry=True)
    passed = bool(torch.equal(expected, actual))
    return {'passed': passed, 'state_file_bytes': path.stat().st_size,
            'save_fsync_ms': save_ms, 'page_cache_load_ms': load_ms,
            'continuation_max_abs_error': float((expected - actual).abs().max()),
            'scope': 'Session state only; excludes model loading, reboot and cold-disk latency.'}


def memory_worker(args, p):
    """One fresh process per cell; lifetime peak includes checkpoint/model loading."""
    folder = args.artifacts / f'nano-{args.arm}-{args.seed}'
    identity = json.loads((folder / 'identity.json').read_text())
    start = time.perf_counter_ns()
    m = load_model(folder, {'identity': identity})
    load_ms = (time.perf_counter_ns() - start) / 1e6
    gc.collect()
    baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    valid = np.memmap(args.data / 'valid.bin', mode='r', dtype='<u2')
    ids = prompt(valid, args.seed, args.context, p['decode_tokens'])
    with torch.inference_mode():
        z, state = m(ids[:, :args.context], carry=True)
        before = storage_stats(state)
        del z
        z, state = m(ids[:, args.context:args.context + 1], state, carry=True)
        after = storage_stats(state)
        del z
        with tempfile.TemporaryDirectory() as td:
            saved = persistence(m, state, ids[:, args.context + 1:args.context + 9], td)
    row = {'arm': args.arm, 'seed': args.seed, 'context': args.context,
           'model_load_page_cache_ms': load_ms,
           'process_lifetime_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
           'process_peak_rss_before_inference_bytes': baseline,
           'rss_scope': 'Fresh-process lifetime high-water mark, including Python, checkpoint loading, model, inference and persistence; Linux ru_maxrss.',
           'state_after_prefill': before, 'state_after_one_decode': after,
           'persistence': saved}
    write_json(args.out, row)


def run(args, p):
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / 'protocol.json', p)
    write_json(args.out / 'environment.json', metadata())
    hashes = corpus_hashes(args.data)
    write_json(args.out / 'corpus_hashes.json', hashes)
    valid = np.memmap(args.data / 'valid.bin', mode='r', dtype='<u2')
    if int(valid.max()) >= 4096:
        raise ValueError('Invalid token ID')
    provenance, checks, raw, case_checks = {}, {}, [], {}
    order = random.Random(p['order_seed'])
    run_started = time.perf_counter()
    for seed in p['seeds']:
        models = {}
        for arm in p['arms']:
            key = f'{arm}-{seed}'
            folder = args.artifacts / f'nano-{key}'
            prov = verify_checkpoint(folder, hashes)
            if prov['identity']['config']['arm'] != arm or prov['identity']['seed'] != seed:
                raise ValueError('Arm/seed identity mismatch')
            provenance[key] = prov
            models[arm] = load_model(folder, prov)
            x = prompt(valid, seed, 273, 32)
            with tempfile.TemporaryDirectory() as td, torch.inference_mode():
                checks[key] = check_model(models[arm], x, td)
            print(json.dumps({'event': 'correctness', 'checkpoint': key,
                              'passed': checks[key]['passed']}), flush=True)
            write_json(args.out / 'checks.json', checks)
        write_json(args.out / 'provenance.json', provenance)
        with torch.inference_mode():
            for context in p['contexts']:
                ids = prompt(valid, seed, context, p['decode_tokens'])
                x, following = ids[:, :context], ids[:, context:]
                for repetition in range(-p['warmups'], p['repetitions']):
                    arms = list(p['arms'])
                    order.shuffle(arms)
                    for position, arm in enumerate(arms):
                        m = models[arm]
                        (z, full_state), full_ms = timed(lambda: m(x, carry=True))
                        last = z[:, -1].clone()
                        full_finite = bool(torch.isfinite(z).all())
                        del z
                        (z, chunk_state), chunk_ms = timed(lambda: chunk_prefill(m, x, p['chunk_size']))
                        err = float((last - z[:, -1]).abs().max())
                        finite = full_finite and bool(torch.isfinite(z).all())
                        del z, chunk_state, last
                        case = f'{arm}-{seed}-{context}'
                        cc = case_checks.setdefault(case, {'max_abs_last_logit_error': 0.0, 'finite': True})
                        cc['max_abs_last_logit_error'] = max(cc['max_abs_last_logit_error'], err)
                        cc['finite'] = cc['finite'] and finite
                        cc['passed'] = cc['finite'] and cc['max_abs_last_logit_error'] <= p['correctness_abs_tolerance']
                        state = full_state
                        del full_state
                        decode_ms = []
                        for token in following.split(1, dim=1):
                            (z, state), latency = timed(lambda: m(token, state, carry=True))
                            if not bool(torch.isfinite(z).all()):
                                cc['finite'] = cc['passed'] = False
                            decode_ms.append(latency)
                            del z
                        del state
                        if repetition >= 0:
                            row = {'arm': arm, 'seed': seed, 'context': context,
                                   'repetition': repetition, 'position_in_block': position,
                                   'full_prefill_ms': full_ms, 'chunk256_prefill_ms': chunk_ms,
                                   'decode_ms': decode_ms, 'input_sha256': hashlib.sha256(ids.numpy().tobytes()).hexdigest()}
                            raw.append(row)
                            with (args.out / 'timings.jsonl').open('a') as f:
                                f.write(json.dumps(row, allow_nan=False) + '\n')
                    if repetition in [-1, p['repetitions'] - 1]:
                        print(json.dumps({'event': 'timing_block', 'seed': seed,
                                          'context': context, 'repetition': repetition,
                                          'elapsed_seconds': time.perf_counter() - run_started}), flush=True)
                write_json(args.out / 'case_checks.json', case_checks)
        del models, m
        gc.collect()
    # Timing is finished before independent memory workers begin.
    memory = []
    for seed in p['seeds']:
        for context in p['contexts']:
            for arm in p['arms']:
                dest = args.out / 'memory' / f'{arm}-{seed}-{context}.json'
                cmd = [sys.executable, str(HERE / 'benchmark.py'), '--worker',
                       '--artifacts', str(args.artifacts), '--data', str(args.data),
                       '--out', str(dest), '--arm', arm, '--seed', str(seed), '--context', str(context)]
                try:
                    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                except subprocess.TimeoutExpired:
                    completed = None
                if completed is None:
                    row = {'arm': arm, 'seed': seed, 'context': context, 'status': 'timeout',
                           'error': 'Fresh-process memory case exceeded 180 seconds.'}
                elif completed.returncode:
                    row = {'arm': arm, 'seed': seed, 'context': context, 'status': 'failed',
                           'error': completed.stderr[-4000:]}
                else:
                    row = json.loads(dest.read_text())
                    row['status'] = 'complete'
                memory.append(row)
            print(json.dumps({'event': 'memory_block', 'seed': seed, 'context': context}), flush=True)
    write_json(args.out / 'memory.json', memory)
    write_json(args.out / 'completion.json', {
        'campaign_finished': True,
        'complete': all(r.get('status') == 'complete' for r in memory), 'timing_rows': len(raw),
        'expected_timing_rows': len(p['arms']) * len(p['seeds']) * len(p['contexts']) * p['repetitions'],
        'memory_cases': len(memory), 'elapsed_seconds': time.perf_counter() - run_started,
        'protocol_sha256': sha(HERE / 'protocol.json'),
        'harness_sha256': {f: sha(HERE / f) for f in ['benchmark.py', 'checks.py', 'protocol.json']}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifacts', type=Path, required=True)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--worker', action='store_true')
    ap.add_argument('--arm')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--context', type=int)
    a = ap.parse_args()
    a.artifacts, a.data, a.out = a.artifacts.resolve(), a.data.resolve(), a.out.resolve()
    p = json.loads((HERE / 'protocol.json').read_text())
    configure(p)
    if a.worker:
        memory_worker(a, p)
    else:
        run(a, p)


if __name__ == '__main__':
    main()
