"""Diagnostic profiling and per-leaf storage, kept outside benchmark timing."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cog-efficiency-001'))
import benchmark as parent
from checks import storage_stats, compact_clone


def leaves(value, path='state'):
    if isinstance(value, torch.Tensor):
        yield {'path': path, 'shape': list(value.shape),
               'stride': list(value.stride()), 'offset': value.storage_offset(),
               'contiguous': value.is_contiguous(),
               'logical_bytes': value.numel() * value.element_size(),
               'backing_bytes': value.untyped_storage().nbytes()}
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            yield from leaves(child, f'{path}[{i}]')
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from leaves(child, f'{path}[{key!r}]')


def storage_report(model, state):
    return {'total': storage_stats(state),
            'compact_diagnostic': storage_stats(compact_clone(state)),
            'layers': [{'index': i, 'kind': type(layer.mix).__name__,
                        **storage_stats(st), 'leaves': list(leaves(st))}
                       for i, (layer, st) in enumerate(zip(model.layers, state))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifacts', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--variant', default='original')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    p = json.loads((HERE / 'protocol.json').read_text())
    parent.configure(p)
    data = a.artifacts / 'nano-shared-corpus'
    hashes = parent.corpus_hashes(data)
    valid = np.memmap(data / 'valid.bin', mode='r', dtype='<u2')
    report = {}
    for arm in ['liquid', 'gru', 'gqa']:
        folder = a.artifacts / f'nano-{arm}-17'
        provenance = parent.verify_checkpoint(folder, hashes)
        model = parent.load_model(folder, provenance)
        if arm == 'liquid' and a.variant != 'original':
            from optimized_runtime import make_variant
            model = make_variant(model, a.variant)
        ids = parent.prompt(valid, 17, 1024, 32)
        with torch.inference_mode():
            logits, state = model(ids[:, :1024], carry=True)
            before = storage_report(model, state)
            del logits
            logits, state = model(ids[:, 1024:1025], state, carry=True)
            after = storage_report(model, state)
            del logits
            for _ in range(3):
                logits, _ = model(ids[:, 1025:1026], state, carry=True)
            hooks = []
            ranges = {}
            def start(module, _):
                name = type(module).__name__
                cm = torch.profiler.record_function('mixer::' + name)
                cm.__enter__(); ranges[id(module)] = cm
            def stop(module, _, output):
                ranges.pop(id(module)).__exit__(None, None, None)
            for layer in model.layers:
                hooks.extend([layer.mix.register_forward_pre_hook(start),
                              layer.mix.register_forward_hook(stop)])
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                for token in ids[:, 1025:].split(1, 1):
                    logits, state = model(token, state, carry=True)
            for hook in hooks:
                hook.remove()
            events = [{'name': e.key, 'count': e.count,
                       'self_cpu_us': e.self_cpu_time_total,
                       'total_cpu_us': e.cpu_time_total}
                      for e in prof.key_averages()]
        events.sort(key=lambda e: e['self_cpu_us'], reverse=True)
        report[arm] = {'variant': a.variant if arm == 'liquid' else 'original',
                       'checkpoint_sha256': provenance['checkpoint_sha256'],
                       'source_sha256': provenance['identity']['source'],
                       'input_sha256': __import__('hashlib').sha256(ids.numpy().tobytes()).hexdigest(),
                       'seed': 17, 'context': 1024,
                       'state_after_prefill': before,
                       'state_after_one_decode': after,
                       'profile_decode_calls': 31,
                       'events': events,
                       'profile_scope': 'Instrumented diagnostic; never used as benchmark latency.'}
        parent.write_json(a.out / 'profile.json', report)
        print(json.dumps({'arm': arm, 'prefill': before['total'], 'one_decode': after['total'],
                          'top_ops': events[:8]}), flush=True)
    parent.write_json(a.out / 'environment.json', parent.metadata())


if __name__ == '__main__':
    main()
