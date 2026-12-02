"""One fixed final-panel evaluation, gated on four completed matched fits.

The reserved panel is not opened or hashed until original/independent/pairs/wider
all pass the completion, identity and checkpoint-integrity gate. No training,
model selection or hyperparameter adaptation occurs here. Repeated invocation
returns an already completed matching result instead of rescoring the panel.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.nn import functional as F

from train import (HERE, REFERENCE, DEFAULT_CHECKPOINT, canonical_hash, sha,
                   atomic_json, make_model, hidden, TARGETS_PER_STEP, window_order)

ARMS = ('original', 'independent', 'pairs', 'wider')
SEED = 9401
STEPS = 8192
EXPOSURE = STEPS * TARGETS_PER_STEP
BASE_CHECKPOINT_SHA = '54f5195d2f7f9b09055810f10a1f4eb1e2d81ce983939ec1bccb0963093305e9'
FINAL_SHA = 'a013c67a3859700d7570027ce2f38be880db42f1e639aefa43f3e09dfe85c08d'
FINAL_SHAPE = (384, 129)
FINAL_TARGETS = 49_152
BOOTSTRAP_SEED = 94_103
BOOTSTRAP_DRAWS = 10_000


class GateNotReady(ValueError):
    """At least one required completed fit is absent or partial."""


def comparable_identity(identity):
    """Strip only expected arm/capacity differences and CUDA device ordinal.

    GPU0 and GPU1 may have different process-visible ordinals, but device type,
    model name, dtype, versions and all numerical settings must still agree.
    """
    result = copy.deepcopy(identity)
    result.pop('arm', None)
    result.pop('parameters', None)
    runtime = result.get('runtime', {})
    device = str(runtime.get('device', ''))
    if device == 'cuda' or device.startswith('cuda:'):
        runtime['device'] = 'cuda'
    return result


def validate_fit_records(records):
    """Validate in-memory fit records; this pure gate never accesses final data."""
    if set(records) != set(ARMS):
        raise GateNotReady('all four required arms must be present')
    common = None
    for arm in ARMS:
        record = records[arm]
        identity = record['identity']
        receipt = record['receipt']
        if (receipt.get('training_complete') is not True or receipt.get('steps') != STEPS
                or receipt.get('exposure') != EXPOSURE or receipt.get('budget_targets') != EXPOSURE):
            raise GateNotReady(f'{arm} has not completed the declared {STEPS}-step budget')
        if (identity.get('arm') != arm or identity.get('continuation_seed') != SEED
                or identity.get('budget_steps') != STEPS or identity.get('budget_targets') != EXPOSURE
                or identity.get('batch') != 32 or identity.get('context') != 128):
            raise ValueError(f'{arm} has a different arm, seed or exposure protocol')
        if (receipt.get('arm') != arm or receipt.get('continuation_seed') != SEED
                or receipt.get('identity_sha256') != canonical_hash(identity)):
            raise ValueError(f'{arm} receipt does not bind its fit identity')
        if identity.get('source_checkpoint', {}).get('checkpoint_sha256') != BASE_CHECKPOINT_SHA:
            raise ValueError(f'{arm} uses a different starting checkpoint')
        if not identity.get('window_order_sha256') or not identity.get('sources'):
            raise ValueError(f'{arm} lacks source/order provenance')
        normalized = comparable_identity(identity)
        if common is None:
            common = normalized
        elif normalized != common:
            raise ValueError(f'{arm} has a mismatched source, data order or training configuration')
    return common


def current_training_sources():
    result = {name: sha(HERE / name) for name in ('train.py', 'model.py', 'comparison.py', 'multiread.py')}
    result['reference/checkpoint_adapter.py'] = sha(REFERENCE / 'checkpoint_adapter.py')
    return result


def verify_completed_fits(root):
    """Read only fit artifacts. Reserved final.npy is deliberately absent here."""
    records = {}
    for arm in ARMS:
        prefix = Path(root) / f'{arm}-{SEED}'
        fit_path = prefix.with_suffix('.fit.json')
        receipt_path = prefix.with_suffix('.receipt.json')
        state_path = prefix.with_suffix('.resume.pt')
        if not all(path.is_file() for path in (fit_path, receipt_path, state_path)):
            raise GateNotReady(f'{arm} fit/receipt/checkpoint files are missing')
        fit = json.loads(fit_path.read_text())
        receipt = json.loads(receipt_path.read_text())
        if fit.get('identity_sha256') != canonical_hash(fit['identity']):
            raise ValueError(f'{arm} fit manifest identity hash is invalid')
        records[arm] = {'identity': fit['identity'], 'receipt': receipt, 'checkpoint_path': state_path}
    common = validate_fit_records(records)
    if common['sources'] != current_training_sources():
        raise ValueError('current reconstruction/training source differs from the completed fit sources')
    expected_order = hashlib.sha256(window_order(SEED).astype('<i8').tobytes()).hexdigest()
    if common['window_order_sha256'] != expected_order:
        raise ValueError('recorded data order differs from the fixed continuation-seed order')
    # Only after the metadata gate, verify the immutable content and saved state.
    for arm, record in records.items():
        digest = sha(record['checkpoint_path'])
        if digest != record['receipt'].get('checkpoint_sha256'):
            raise ValueError(f'{arm} checkpoint SHA-256 differs from its receipt')
        saved = torch.load(record['checkpoint_path'], map_location='cpu', weights_only=True)
        if (saved.get('identity') != record['identity']
                or saved.get('identity_sha256') != canonical_hash(record['identity'])
                or saved.get('steps') != STEPS or saved.get('exposure') != EXPOSURE):
            raise ValueError(f'{arm} checkpoint disagrees with the completed fit identity/exposure')
        record['checkpoint_sha256'] = digest
        # Keep only model tensors; optimizer history is not needed for evaluation.
        record['model_state'] = saved['model']
        del saved
    return records, common


def read_final_panel(path):
    """Verify and load the same byte buffer, only after the completion gate."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != FINAL_SHA:
        raise ValueError('reserved final panel hash mismatch')
    panel = np.load(io.BytesIO(data), allow_pickle=False)
    if panel.dtype != np.uint16 or panel.shape != FINAL_SHAPE:
        raise ValueError('reserved final panel must be uint16 shape384x129')
    return panel


def score_model(model, panel, device, microbatch=4, head_chunk=128):
    model.eval()
    per_story = []
    rows = torch.from_numpy(panel.astype(np.int64))
    with torch.inference_mode():
        for batch in rows.split(microbatch):
            batch = batch.to(device)
            features, _ = hidden(model, batch[:, :-1])
            labels = batch[:, 1:].reshape(-1)
            parts = []
            for features_chunk, labels_chunk in zip(features.reshape(-1, 64).split(head_chunk),
                                                    labels.split(head_chunk)):
                losses = F.cross_entropy(F.linear(features_chunk, model.core.emb.weight),
                                         labels_chunk, reduction='none')
                if not torch.isfinite(losses).all():
                    raise FloatingPointError('nonfinite reserved-panel loss')
                parts.append(losses.double().cpu())
            window_losses = torch.cat(parts).reshape(-1, 128).mean(-1)
            per_story.extend(window_losses.tolist())
    if len(per_story) != FINAL_SHAPE[0]:
        raise ValueError('final evaluation did not score all384 windows')
    return np.asarray(per_story, dtype=np.float64)


def paired_bootstrap(results):
    """Prespecified pairs-minus-control contrasts, resampling matched story rows."""
    controls = ('original', 'independent', 'wider')
    differences = np.stack([results['pairs'] - results[control] for control in controls])
    samples = np.empty((len(controls), BOOTSTRAP_DRAWS), dtype=np.float64)
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    for start in range(0, BOOTSTRAP_DRAWS, 1000):
        count = min(1000, BOOTSTRAP_DRAWS - start)
        indices = generator.integers(0, FINAL_SHAPE[0], size=(count, FINAL_SHAPE[0]))
        for j, delta in enumerate(differences):
            samples[j, start:start+count] = delta[indices].mean(axis=1)
    return {f'pairs_minus_{control}': {
        'mean_delta_nats': float(differences[j].mean()),
        'percentile_95_interval': np.quantile(samples[j], [.025, .975]).tolist(),
        'stories_with_lower_pairs_loss': int((differences[j] < 0).sum()),
        'story_count': FINAL_SHAPE[0], 'negative_favors_pairs': True,
        'bootstrap_draws': BOOTSTRAP_DRAWS, 'bootstrap_seed': BOOTSTRAP_SEED,
        'resampling_unit': 'paired story windows', 'multiplicity_adjustment': 'none',
        'captures_training_seed_uncertainty': False}
        for j, control in enumerate(controls)}


def evaluate(args):
    args.out.mkdir(parents=True, exist_ok=True)
    gate_path = args.out / 'final_evaluation_gate.json'
    try:
        if args.seed != SEED:
            raise ValueError('this fixed panel is specified for continuation seed9401 only')
        if args.threads < 1 or args.microbatch < 1 or args.head_chunk < 1:
            raise ValueError('evaluation threads, microbatch and head chunk must be positive')
        records, common = verify_completed_fits(args.out)
        if sha(args.checkpoint) != BASE_CHECKPOINT_SHA:
            raise ValueError('provided source checkpoint has the wrong SHA-256')
    except GateNotReady as error:
        result = {'status': 'skipped_incomplete_fits', 'reason': str(error), 'final_panel_opened': False}
        atomic_json(gate_path, result); print(json.dumps(result), flush=True)
        return 3
    except (ValueError, KeyError, OSError) as error:
        result = {'status': 'rejected_fit_identity', 'reason': str(error), 'final_panel_opened': False}
        atomic_json(gate_path, result); print(json.dumps(result), flush=True)
        return 2
    gate = {'status': 'eligible', 'final_panel_opened': False, 'continuation_seed': SEED,
            'steps_per_arm': STEPS, 'additional_targets_per_arm': EXPOSURE,
            'checkpoint_sha256': {arm: records[arm]['checkpoint_sha256'] for arm in ARMS},
            'shared_training_identity_sha256': canonical_hash(common)}
    atomic_json(gate_path, gate)
    if args.gate_only:
        print(json.dumps(gate), flush=True)
        return 0
    output_path = args.out / 'final_results.json'
    if output_path.exists():
        existing = json.loads(output_path.read_text())
        if (existing.get('status') != 'completed' or existing.get('final_panel_sha256') != FINAL_SHA
                or existing.get('checkpoint_sha256') != gate['checkpoint_sha256']):
            raise ValueError('existing final results do not match this complete fitted panel; refusing overwrite')
        print(json.dumps({'status': 'already_completed', 'output': str(output_path),
                          'final_panel_reopened': False}), flush=True)
        return 0
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda') or (device.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('requested evaluation device is unavailable or unsupported')
    # The final panel is first accessed here, after every required fit gate and
    # execution precondition. Mark validation failures without claiming results.
    gate['final_panel_access_attempted'] = True
    atomic_json(gate_path, gate)
    try:
        panel = read_final_panel(args.data / 'final.npy')
    except (ValueError, OSError) as error:
        gate.update(status='rejected_final_data', reason=str(error),
                    final_panel_opened=True if isinstance(error, ValueError) else None)
        atomic_json(gate_path, gate)
        print(json.dumps(gate), flush=True)
        return 2
    gate['final_panel_opened'] = True
    gate['final_panel_sha256'] = FINAL_SHA
    atomic_json(gate_path, gate)
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    results = {}; summaries = {}; start = time.monotonic()
    for arm in ARMS:
        identity = records[arm]['identity']
        model, source_receipt = make_model(arm, args.checkpoint, identity['initialization_seed'])
        if source_receipt != identity['source_checkpoint']:
            raise ValueError('provided source checkpoint does not match the fit source receipt')
        for layer in model.core.blocks:
            comparison = getattr(layer, 'comparison', None)
            if comparison is not None and comparison.mode == 'pairs':
                comparison.projection = identity['pair_projection']
        model.load_state_dict(records[arm]['model_state'], strict=True)
        model.to(device=device, dtype=torch.float32)
        values = score_model(model, panel, device, args.microbatch, args.head_chunk)
        results[arm] = values
        mean = float(values.mean())
        summaries[arm] = {'mean_nats_per_target': mean, 'perplexity': math.exp(mean),
            'per_story_nats': values.tolist(), 'story_rows': list(range(FINAL_SHAPE[0])),
            'parameters': identity['parameters'], 'identity': identity,
            'checkpoint_sha256': records[arm]['checkpoint_sha256']}
        del model
        print(json.dumps({'arm': arm, 'final_nats': mean, 'targets': FINAL_TARGETS}), flush=True)
    report = {'status': 'completed', 'final_panel_sha256': FINAL_SHA,
        'checkpoint_sha256': gate['checkpoint_sha256'], 'shared_training_identity': common,
        'evaluation_source_sha256': sha(Path(__file__)), 'pretraining_seeds': [8242],
        'continuation_seeds': [SEED], 'steps_per_arm': STEPS,
        'additional_training_targets_per_arm': EXPOSURE, 'final_windows': FINAL_SHAPE[0],
        'final_targets_per_arm': FINAL_TARGETS, 'optimizer_updates_during_evaluation': 0,
        'runtime': {'torch': str(torch.__version__), 'numpy': str(np.__version__),
                    'device': str(device), 'dtype': 'float32', 'threads': args.threads,
                    'microbatch': args.microbatch, 'head_chunk': args.head_chunk, 'tf32': False},
        'models': summaries, 'paired_comparisons': paired_bootstrap(results),
        'evaluation_seconds': time.monotonic() - start,
        'limitations': [
            'One shared pretrained seed and one continuation seed; story bootstrap does not measure seed uncertainty.',
            'Three prespecified pairwise percentile intervals are unadjusted for multiple comparisons.',
            'The384 equal-length windows are the resampling units; correlated story distributions can limit generalization.',
            'Language loss alone does not prove that the operator performs relational memory composition.',
            'No relation ablation, attention baseline, GRU baseline or wider multi-seed claim is supplied by this evaluation.',
            'The panel was reserved in the source data manifest; this evaluator cannot prove that no other historical process has ever accessed it.'
        ]}
    atomic_json(output_path, report)
    print(json.dumps({'status': 'completed', 'output': str(output_path),
                      'paired_comparisons': report['paired_comparisons']}), flush=True)
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='directory containing the four fit artifacts')
    parser.add_argument('--data', type=Path, required=True, help='verified Full-003 data directory')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--microbatch', type=int, default=4)
    parser.add_argument('--head-chunk', type=int, default=128)
    parser.add_argument('--gate-only', action='store_true', help='verify completed fits without accessing final.npy')
    return parser.parse_args()


if __name__ == '__main__':
    raise SystemExit(evaluate(parse_args()))
