"""Post hoc necessity diagnostics on the reused development panel; no training.

This reconstructs the audited architecture and strictly loads each trained state.
It never reads a reserved test panel, changes a checkpoint, or resumes training.
Removing trained residual paths does not approximate training without those paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def run(args):
    source = args.source.resolve()
    output = args.output.resolve()
    destination = args.result.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((output / 'OUTPUT_SHA256.json').read_text())
    final = json.loads((output / 'fits/final_results.json').read_text())
    assert sha(output / 'fits/final_results.json') == manifest['fits/final_results.json']
    assert final['status'] == 'completed' and final['steps_per_arm'] == 8192
    assert final['additional_training_targets_per_arm'] == 33_554_432
    dev_path = output / 'dev.npy'
    dev_sha = sha(dev_path)
    assert dev_sha == final['shared_training_identity']['development_sha256']
    assert dev_sha == '988970f0dd53bc8b4b80bc045d749d0e3f3a761e1c9dfa12aaa0acf1139a1d91'
    for relative, expected in final['shared_training_identity']['sources'].items():
        path = (source.parent / 'cog040_native_sparse_impl/checkpoint_adapter.py'
                if relative == 'reference/checkpoint_adapter.py' else source / relative)
        assert sha(path) == expected, f'Source mismatch: {relative}'
    sys.path.insert(0, str(source))
    from model import extend
    from checkpoint_adapter import build_reference
    from train import development_loss

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    panel = np.load(dev_path, allow_pickle=False)
    assert panel.shape == (192, 129) and panel.dtype == np.uint16
    result = {
        'study': 'COG-Memory-Comparison-003-posthoc-development-ablation',
        'script_sha256': sha(__file__), 'development_sha256': dev_sha,
        'panel_status': 'previously reused development panel; exploratory',
        'stories': 192, 'targets': 24576,
        'training_updates': 0, 'reserved_panel_read': False,
        'runtime': {'torch': str(torch.__version__), 'numpy': np.__version__,
                    'device': 'cpu', 'dtype': 'float32', 'threads': args.threads},
        'arms': {},
        'limitations': [
            'Post hoc residual removal diagnoses dependence of these trained checkpoints; it is not retraining an ablated architecture.',
            'Removing all added residuals does not restore the continued-original checkpoint because the backbone co-adapted.',
            'A nonzero relation-path effect does not establish relational reasoning or useful cross-read interaction.',
            'Development data are reused; these results are not fresh confirmation.',
            'CPU FP32 evaluation may differ slightly from original CUDA FP32 arithmetic.',
            'Output weight norms alone do not measure functional importance.',
        ],
    }
    for arm in ('independent', 'pairs'):
        checkpoint_path = output / f'fits/{arm}-9401.resume.pt'
        checkpoint_sha = sha(checkpoint_path)
        assert checkpoint_sha == manifest[f'fits/{arm}-9401.resume.pt']
        assert checkpoint_sha == final['checkpoint_sha256'][arm]
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        identity = checkpoint['identity']
        assert checkpoint['identity_sha256'] == canonical_hash(identity)
        assert identity == final['models'][arm]['identity']
        assert checkpoint['steps'] == 8192 and checkpoint['exposure'] == 33_554_432
        base = build_reference()
        model = extend(base, arm, seed=identity['initialization_seed'])
        del base
        for layer in model.core.blocks:
            layer.comparison.projection = identity['pair_projection']
        model.load_state_dict(checkpoint['model'], strict=True)
        model.eval()
        assert sum(p.numel() for p in model.parameters()) == identity['parameters']
        official_dev = checkpoint['evaluations'][-1]
        assert official_dev['step'] == 8192
        saved_heads = []
        norms = []
        for index, layer in enumerate(model.core.blocks):
            content = layer.comparison.read_out.weight.detach().clone()
            nonlinear = layer.comparison.relation_out.weight.detach().clone()
            saved_heads.append((content, nonlinear))
            norms.append({'layer': index, 'read_out_frobenius': float(content.norm()),
                          'read_out_max_abs': float(content.abs().max()),
                          'nonlinear_out_frobenius': float(nonlinear.norm()),
                          'nonlinear_out_max_abs': float(nonlinear.abs().max())})
        arm_result = {'checkpoint_sha256': checkpoint_sha,
                      'identity_sha256': checkpoint['identity_sha256'],
                      'official_cuda_development_nats': official_dev['development_nats'],
                      'output_head_norms': norms, 'conditions': {}}
        result['arms'][arm] = arm_result
        del checkpoint
        conditions = ('intact', 'all_added_outputs_zero') if arm == 'independent' else (
            'intact', 'relation_output_zero', 'raw_content_output_zero', 'all_added_outputs_zero')
        intact_nats = None
        for condition in conditions:
            with torch.no_grad():
                for layer, (content, nonlinear) in zip(model.core.blocks, saved_heads):
                    layer.comparison.read_out.weight.copy_(content)
                    layer.comparison.relation_out.weight.copy_(nonlinear)
                    if condition in ('raw_content_output_zero', 'all_added_outputs_zero'):
                        layer.comparison.read_out.weight.zero_()
                    if condition in ('relation_output_zero', 'all_added_outputs_zero'):
                        layer.comparison.relation_out.weight.zero_()
            start = time.monotonic()
            nats = development_loss(model, panel, torch.device('cpu'), 4, 128)
            if condition == 'intact':
                intact_nats = nats
                error = abs(nats - official_dev['development_nats'])
                # A compatibility gate, not a numerical equality claim across devices.
                assert error < 1e-4, f'CPU/CUDA intact loss differs materially: {arm}: {error}'
            arm_result['conditions'][condition] = {
                'nats_per_target': nats, 'delta_from_intact_nats': nats - intact_nats,
                'evaluation_seconds': time.monotonic() - start,
            }
            atomic_json(destination, result)
            print(json.dumps({'arm': arm, 'condition': condition,
                              **arm_result['conditions'][condition]}), flush=True)
        assert sha(checkpoint_path) == checkpoint_sha
        del model
    result['status'] = 'completed'
    atomic_json(destination, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=3)
    run(parser.parse_args())
