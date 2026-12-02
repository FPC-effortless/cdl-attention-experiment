"""Matched, resumable native-COG continuations on the exact Full-003 train tape.

This is a new continuation recipe with a fresh AdamW optimizer, not restoration
of the pretrained checkpoint's optimizer. Development data is evaluation-only.
No run is launched merely by importing this file. All scientific fits are explicit.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from model import HERE, REFERENCE, DEFAULT_CHECKPOINT, load_reference, extend, wider_control, hidden

ARMS = ('original', 'joint', 'pooled', 'linear', 'independent', 'pairs', 'pairs_cycle', 'wider')
TAPE_SHA = '6f77f51e4a9f1bbfe1a9ee43c57af97ad5e7f3a819a2ed324510f5ce63894915'
MANIFEST_SHA = 'cc686a89e123bd8c6e0f6ddb0b6efab64655a1e2f35909d14f328c4dc10106e0'
DEV_SHA = '988970f0dd53bc8b4b80bc045d749d0e3f3a761e1c9dfa12aaa0acf1139a1d91'
TAPE_TOKENS = 462_294_439
DEFAULT_TARGETS = 115_576_832
CONTEXT = 128
BATCH = 32
TARGETS_PER_STEP = CONTEXT * BATCH


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w') as handle:
        json.dump(value, handle, indent=2)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('wb') as handle:
        torch.save(value, handle)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def capture_rng():
    legacy = np.random.get_state()
    return {'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'python': random.getstate(),
            'numpy': {'kind': legacy[0], 'keys': torch.tensor(legacy[1].astype(np.int64)),
                      'position': int(legacy[2]), 'has_gauss': int(legacy[3]),
                      'cached_gaussian': float(legacy[4])}}


def restore_rng(value):
    torch.set_rng_state(value['torch_cpu'])
    if value['torch_cuda']:
        if not torch.cuda.is_available():
            raise ValueError('CUDA RNG checkpoint cannot resume on CPU')
        torch.cuda.set_rng_state_all(value['torch_cuda'])
    random.setstate(value['python'])
    state = value['numpy']
    np.random.set_state((state['kind'], state['keys'].cpu().numpy().astype(np.uint32),
                         state['position'], state['has_gauss'], state['cached_gaussian']))


def rate_for_step(step, total_steps, peak=3e-4, floor=3e-5):
    """Zero-based step; schedule depends on full fit budget, never --until."""
    if not 0 <= step < total_steps:
        raise ValueError('step outside fit budget')
    warm = max(1, math.ceil(total_steps * .02))
    if step < warm:
        return peak * (step + 1) / warm
    progress = (step - warm) / max(1, total_steps - warm - 1)
    return floor + (peak - floor) * (1 + math.cos(math.pi * progress)) / 2


def window_order(seed):
    # Omit only the final incomplete 38-target window. Every arm then receives
    # exactly 4096 targets per step, with no padded target or exposure mismatch.
    count = (TAPE_TOKENS - 1) // CONTEXT
    return np.random.default_rng(seed).permutation(count)


def make_model(arm, source_checkpoint, initialization_seed):
    base, source_receipt = load_reference(source_checkpoint)
    if arm == 'original':
        model = base
    elif arm == 'wider':
        target = extend(base, 'pairs', seed=initialization_seed)
        target_parameters = sum(p.numel() for p in target.parameters())
        del target
        model = wider_control(base, target_parameters, seed=initialization_seed + 1000)
    elif arm == 'pairs_cycle':
        model = extend(base, 'pairs', pair_set='cycle', seed=initialization_seed)
    else:
        model = extend(base, arm, seed=initialization_seed)
    return model, source_receipt


def projected_loss(features, embedding, labels):
    return F.cross_entropy(F.linear(features, embedding), labels, reduction='sum')


def development_loss(model, panel, device, microbatch, head_chunk):
    was_training = model.training
    model.eval()
    total = 0.; targets = 0
    with torch.inference_mode():
        for rows in torch.from_numpy(panel.astype(np.int64)).split(microbatch):
            rows = rows.to(device)
            features, _ = hidden(model, rows[:, :-1])
            labels = rows[:, 1:].reshape(-1)
            features = features.reshape(-1, 64)
            for f, y in zip(features.split(head_chunk), labels.split(head_chunk)):
                value = projected_loss(f, model.core.emb.weight, y)
                if not torch.isfinite(value):
                    raise FloatingPointError('nonfinite development loss')
                total += float(value)
                targets += y.numel()
    model.train(was_training)
    assert targets == 24_576
    return total / targets


def run(args):
    wall_started = time.monotonic()
    requested_signal = {'name': None}
    def request_stop(signum, frame):
        # Never serialize from a signal handler or interrupt an optimizer update.
        requested_signal['name'] = signal.Signals(signum).name
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    if args.total_steps is not None:
        args.budget_targets = args.total_steps * TARGETS_PER_STEP
    elif args.budget_targets is None:
        args.budget_targets = DEFAULT_TARGETS
    if not 0 <= args.seed < 2**32 or args.threads < 1:
        raise ValueError('seed must be uint32 and threads must be positive')
    if args.budget_targets <= 0 or args.budget_targets % TARGETS_PER_STEP:
        raise ValueError('budget-targets must be a positive multiple of 4096')
    if not 1 <= args.microbatch <= BATCH or BATCH % args.microbatch:
        raise ValueError('microbatch must divide batch32')
    if args.head_chunk <= 0 or args.save_every <= 0 or args.eval_every <= 0 or args.retain_every <= 0:
        raise ValueError('chunk/save/evaluation intervals must be positive')
    if not 0 < args.lr_floor <= args.lr:
        raise ValueError('expected 0 < lr-floor <= lr')
    if args.checkpoint_grace < 0 or (args.max_seconds is not None and args.max_seconds <= args.checkpoint_grace):
        raise ValueError('max-seconds must exceed the nonnegative checkpoint-grace')
    total_steps = args.budget_targets // TARGETS_PER_STEP
    order = window_order(args.seed)
    if total_steps * BATCH > len(order):
        raise ValueError('this recipe uses one shuffled full-window traversal, not multiple epochs')
    until = total_steps if args.until is None else args.until
    if not 0 <= until <= total_steps:
        raise ValueError('--until must lie within the declared full fit budget')

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('only CPU or CUDA FP32 is supported')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    tape = args.data / 'stream.u16'; manifest = args.data / 'manifest.json'
    if tape.stat().st_size != TAPE_TOKENS * 2 or sha(tape) != TAPE_SHA:
        raise ValueError('training tape size/hash mismatch')
    if sha(manifest) != MANIFEST_SHA:
        raise ValueError('exact original pack manifest required')
    info = json.loads(manifest.read_text())
    if info['packed_sha256'] != TAPE_SHA or info['supervised_targets'] != TAPE_TOKENS - 1:
        raise ValueError('manifest contents disagree with training identity')
    panel = None
    if not args.train_only:
        dev = args.data / 'dev.npy'
        if sha(dev) != DEV_SHA:
            raise ValueError('development panel hash mismatch')
        panel = np.load(dev, allow_pickle=False)
        if panel.dtype != np.uint16 or panel.shape != (192, 129):
            raise ValueError('invalid development panel shape/dtype')

    initialization_seed = args.seed + 31_639
    model, source_receipt = make_model(args.arm, args.checkpoint, initialization_seed)
    for layer in model.core.blocks:
        comparison = getattr(layer, 'comparison', None)
        if comparison is not None and comparison.mode == 'pairs':
            comparison.projection = args.pair_projection
    model.to(device=device, dtype=torch.float32).train()
    # Isolate continuation randomness from architecture-dependent construction.
    # Private extension initialization remains controlled by initialization_seed.
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if device.type == 'cuda': torch.cuda.manual_seed_all(args.seed)
    sources = {name: sha(HERE / name) for name in ('train.py', 'model.py', 'comparison.py', 'multiread.py')}
    sources['reference/checkpoint_adapter.py'] = sha(REFERENCE / 'checkpoint_adapter.py')
    identity = {'study': 'native-memory-comparison-003-continuation-v1', 'arm': args.arm,
        'continuation_seed': args.seed, 'initialization_seed': initialization_seed,
        'source_checkpoint': source_receipt, 'sources': sources,
        'tape_sha256': TAPE_SHA, 'manifest_sha256': MANIFEST_SHA,
        'development_sha256': DEV_SHA if panel is not None else None,
        'window_order_sha256': hashlib.sha256(order.astype('<i8').tobytes()).hexdigest(),
        'full_window_count': len(order), 'omitted_final_partial_targets': (TAPE_TOKENS - 1) % CONTEXT,
        'budget_targets': args.budget_targets, 'budget_steps': total_steps,
        'batch': BATCH, 'context': CONTEXT, 'microbatch': args.microbatch,
        'head_chunk': args.head_chunk, 'optimizer': 'fresh AdamW', 'betas': [.9, .95],
        'weight_decay': .01, 'gradient_clip_norm': 1., 'lr_peak': args.lr,
        'lr_floor': args.lr_floor, 'warmup_fraction': .02, 'schedule': 'cosine after linear warmup',
        'all_parameters_trainable': True, 'state_reset': 'every independent 128-token training window',
        'pair_projection': args.pair_projection,
        'validation_every_steps': args.eval_every if panel is not None else None,
        'parameters': sum(p.numel() for p in model.parameters()),
        'runtime': {'torch': str(torch.__version__), 'numpy': str(np.__version__),
                    'device': str(device), 'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                    'dtype': 'float32', 'threads': args.threads, 'tf32': False, 'deterministic': True}}
    identity_hash = canonical_hash(identity)
    args.out.mkdir(parents=True, exist_ok=True)
    prefix = args.out / f'{args.arm}-{args.seed}'
    state_path = prefix.with_suffix('.resume.pt')
    lock = prefix.with_suffix('.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    fit_manifest_path = prefix.with_suffix('.fit.json')
    if fit_manifest_path.exists():
        if json.loads(fit_manifest_path.read_text())['identity'] != identity:
            raise ValueError('existing fit manifest has a different source/config/runtime identity')
    else:
        atomic_json(fit_manifest_path, {'identity': identity, 'identity_sha256': identity_hash})
    if args.validate_only:
        print(json.dumps({'status': 'inputs_and_configuration_verified', 'identity_sha256': identity_hash,
                          'arm': args.arm, 'parameters': identity['parameters'], 'optimizer_updates': 0}))
        return

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(.9, .95),
                                  weight_decay=.01, foreach=False, fused=False)
    start = 0; exposure = 0; train_seconds = 0.; validation_seconds = 0.
    training_peak_allocated = 0
    traces = []; evaluations = []
    if state_path.exists():
        saved = torch.load(state_path, map_location='cpu', weights_only=True)
        if saved['identity'] != identity or saved['identity_sha256'] != identity_hash:
            raise ValueError('checkpoint source/config/runtime identity mismatch')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        start = saved['steps']; exposure = saved['exposure']
        train_seconds = saved['train_seconds']; validation_seconds = saved['validation_seconds']
        traces = saved['traces']; evaluations = saved['evaluations']
        training_peak_allocated = saved.get('training_peak_allocated_bytes', 0)
        restore_rng(saved['rng'])
    if exposure != start * TARGETS_PER_STEP or not 0 <= start <= until:
        raise ValueError('checkpoint exposure or requested stage is inconsistent')
    raw = np.memmap(tape, dtype='<u2', mode='r')

    def evaluate(step):
        nonlocal validation_seconds
        if panel is None:
            return
        previous_rng = capture_rng()
        t = time.monotonic()
        nll = development_loss(model, panel, device, args.microbatch, args.head_chunk)
        if device.type == 'cuda': torch.cuda.synchronize(device)
        validation_seconds += time.monotonic() - t
        restore_rng(previous_rng)
        evaluations.append({'step': step, 'exposure': step * TARGETS_PER_STEP,
                            'development_nats': nll, 'targets': 24576, 'selection_use': 'none'})

    def stop_reason():
        if requested_signal['name'] is not None:
            return requested_signal['name']
        if args.max_seconds is not None and time.monotonic() - wall_started >= args.max_seconds - args.checkpoint_grace:
            return 'wall_time_reserve'
        return None

    def save(step, stopped_because=None):
        payload = {'identity': identity, 'identity_sha256': identity_hash,
            'steps': step, 'exposure': step * TARGETS_PER_STEP,
            'train_seconds': train_seconds, 'validation_seconds': validation_seconds,
            'training_peak_allocated_bytes': training_peak_allocated,
            'traces': traces, 'evaluations': evaluations, 'model': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'rng': capture_rng()}
        atomic_checkpoint(state_path, payload)
        checkpoint_hash = sha(state_path)
        milestone = None
        if step > 0 and (step % args.retain_every == 0 or step == total_steps):
            milestone_path = prefix.with_name(prefix.name + f'.step-{step:06d}.pt')
            if milestone_path.exists():
                old = torch.load(milestone_path, map_location='cpu', weights_only=True)
                if old['identity_sha256'] != identity_hash or old['steps'] != step:
                    raise ValueError('retained milestone identity mismatch')
                del old
            else:
                # A later atomic replacement of the latest path leaves this
                # hard link pointing to the immutable completed milestone.
                os.link(state_path, milestone_path)
            milestone = {'file': milestone_path.name, 'sha256': sha(milestone_path),
                         'step': step, 'exposure': step * TARGETS_PER_STEP,
                         'identity_sha256': identity_hash}
            atomic_json(milestone_path.with_suffix('.json'), milestone)
        receipt = {'identity_sha256': identity_hash, 'arm': args.arm, 'continuation_seed': args.seed,
            'steps': step, 'exposure': step * TARGETS_PER_STEP, 'budget_targets': args.budget_targets,
            'training_complete': step == total_steps, 'checkpoint_sha256': checkpoint_hash,
            'retained_milestone': milestone,
            'train_seconds': train_seconds, 'validation_seconds': validation_seconds,
            'train_targets_per_second': step * TARGETS_PER_STEP / train_seconds if train_seconds else None,
            'last_training_nats': traces[-1]['nats'] if traces else None,
            'last_development': evaluations[-1] if evaluations else None,
            'fresh_confirmation': False, 'pretraining_seeds': [8242],
            'stopped_because': stopped_because,
            'wall_seconds_this_invocation': time.monotonic() - wall_started,
            'cuda_peak_allocated_bytes_during_training': training_peak_allocated if device.type == 'cuda' else None}
        atomic_json(prefix.with_suffix('.receipt.json'), receipt)
        print(json.dumps(receipt), flush=True)

    if stop_reason() is not None:
        save(start, stop_reason())
        return
    if start == 0 and not evaluations and panel is not None:
        evaluate(0)
    if until == start:
        save(start)
        return
    for step in range(start, until):
        reason = stop_reason()
        if reason is not None:
            save(step, reason)
            return
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t = time.monotonic()
        indices = order[step * BATCH:(step + 1) * BATCH]
        offsets = CONTEXT * indices[:, None] + np.arange(CONTEXT + 1)[None, :]
        rows = torch.from_numpy(np.asarray(raw[offsets], dtype=np.int64)).to(device)
        lr = rate_for_step(step, total_steps, args.lr, args.lr_floor)
        for group in optimizer.param_groups: group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.
        for micro in rows.split(args.microbatch):
            features, _ = hidden(model, micro[:, :-1])
            features = features.reshape(-1, 64); labels = micro[:, 1:].reshape(-1)
            losses = [activation_checkpoint(projected_loss, f, model.core.emb.weight, y,
                        use_reentrant=False) for f, y in zip(features.split(args.head_chunk), labels.split(args.head_chunk))]
            loss = sum(losses) / TARGETS_PER_STEP
            if not torch.isfinite(loss): raise FloatingPointError('nonfinite training loss')
            loss.backward(); total_loss += float(loss.detach())
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            training_peak_allocated = max(training_peak_allocated, torch.cuda.max_memory_allocated(device))
        train_seconds += time.monotonic() - t
        traces.append({'step': step + 1, 'exposure': (step + 1) * TARGETS_PER_STEP,
                       'nats': total_loss, 'gradient_norm_before_clip': float(gradient_norm), 'lr': lr})
        reason = stop_reason()
        if panel is not None and reason is None and ((step + 1) % args.eval_every == 0 or step + 1 == until):
            evaluate(step + 1)
        reason = stop_reason()
        if ((step + 1) % args.save_every == 0 or (step + 1) % args.retain_every == 0
                or step + 1 == until or reason is not None):
            save(step + 1, reason)
        if reason is not None:
            return


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--seed', type=int, default=9401)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--microbatch', type=int, default=4)
    parser.add_argument('--head-chunk', type=int, default=128)
    parser.add_argument('--pair-projection', choices=('concatenated', 'factorized'), default='concatenated')
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--budget-targets', type=int, help='fixed full fit budget; default115576832 targets')
    budget.add_argument('--total-steps', type=int, help='fixed full fit schedule length; default28217 steps')
    parser.add_argument('--until', type=int, help='absolute step endpoint of this stage, not a new LR budget')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--lr-floor', type=float, default=3e-5)
    parser.add_argument('--save-every', type=int, default=128)
    parser.add_argument('--eval-every', type=int, default=1024)
    parser.add_argument('--retain-every', type=int, default=1024, help='retain immutable fixed-exposure checkpoint milestones')
    parser.add_argument('--train-only', action='store_true', help='disable development reads; changes fit identity')
    parser.add_argument('--validate-only', action='store_true', help='verify inputs and write fit manifest; zero updates')
    parser.add_argument('--max-seconds', type=float, help='gracefully checkpoint at a step boundary before this invocation limit')
    parser.add_argument('--checkpoint-grace', type=float, default=60., help='seconds reserved for final checkpoint/output handling')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
