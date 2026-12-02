"""Fixed-exposure, teacher-trajectory GPU fitting with exact chunk-boundary resume.

Training trajectories are supplied by an expert. This is behavioral cloning,
not on-policy agent training; closed-loop outcomes are evaluated separately.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

from models import ARMS, build_model, detach_state, reference_directory, state_map, state_bytes, supervised_loss


@dataclass(frozen=True)
class TrainConfig:
    arm: str
    seed: int = 60601
    decisions: int = 2_097_152
    batch_size: int = 16
    tbptt: int = 128
    learning_rate: float = .001
    weight_decay: float = .01
    clip_norm: float = 1.
    data_seed: int = 60_601_000
    train_delays: tuple = (0, 16, 64)
    train_families: tuple = (0, 1)
    ff_width: int = 256
    engineering: bool = False
    final_delays: tuple = (0, 64, 256, 1024, 4096)
    final_sessions_per_delay: int = 16
    final_panel_seed: int = 606_034_000


def digest_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def source_manifest():
    root = Path(__file__).resolve().parent
    paths = {name: root / name for name in ('models.py', 'train.py', 'evaluate.py', 'environment.py', 'observations.py', 'PROTOCOL.md')}
    ref = reference_directory()
    paths.update({'native/' + name: ref / name for name in (
        'checkpoint_adapter.py', 'grouped_ffn.py',
        'reference/tinystories_recipe_intake/parameter_budget.py',
        'reference/cog040_lr_bridge/model.py', 'reference/cog040_lr_bridge/scaled_models.py',
        'reference/cog040_lr_bridge/architecture.py', 'reference/cog040_lr_bridge/data.py')})
    records = Path(os.environ.get('COG006_RECORDS_DIR', str(root.parent / 'cog_agent_memory_005'))) / 'records.py'
    paths['records.py'] = records
    return {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}


def identity_for(config):
    from observations import FEATURE_DIM, HEAD_SIZES
    return dict(protocol='cog-agent-memory-006-v1', config=asdict(config),
        feature_dim=FEATURE_DIM, head_sizes=HEAD_SIZES, source_hashes=source_manifest(),
        supervision='expert_teacher_trajectories_only', gradient_horizon=config.tbptt,
        no_gold_state_repair_in_evaluation=True)


def configure_runtime(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def rng_snapshot():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def episode_spec(config, ordinal):
    seed = config.data_seed + ordinal
    rng = np.random.default_rng(seed)
    return dict(seed=seed, delay=int(rng.choice(config.train_delays)),
        family=int(rng.choice(config.train_families)))


def make_batch(specs, device):
    from environment import generate_teacher
    from observations import FEATURE_DIM, HEAD_SIZES
    episodes = [generate_teacher(**spec) for spec in specs]
    lengths = [len(episode[0]) for episode in episodes]
    features = np.zeros((len(episodes), max(lengths), FEATURE_DIM), np.float32)
    targets = {name: np.full(features.shape[:2], -100, np.int64) for name in HEAD_SIZES}
    valid = np.zeros(features.shape[:2], bool)
    sha = hashlib.sha256()
    for row, (x, y, _) in enumerate(episodes):
        features[row, :len(x)] = x
        valid[row, :len(x)] = True
        sha.update(np.ascontiguousarray(x).tobytes())
        for name in HEAD_SIZES:
            targets[name][row, :len(x)] = y[name]
            sha.update(np.ascontiguousarray(y[name]).tobytes())
    return (torch.from_numpy(features).to(device),
        {k: torch.from_numpy(v).to(device) for k, v in targets.items()},
        torch.from_numpy(valid).to(device), sha.hexdigest(), lengths)


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def optimizer_for(model, config):
    return torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
        betas=(.9, .95), weight_decay=config.weight_decay)


def train(config: TrainConfig, output: Path, device='cuda:0', resume=None,
          max_seconds=9000., checkpoint_every=100, max_updates=None):
    from observations import FEATURE_DIM, HEAD_SIZES
    device = torch.device(device)
    if device.type != 'cuda' and not config.engineering:
        raise RuntimeError('Scientific fitting requires a CUDA GPU; CPU is engineering-only.')
    if config.engineering and (max_updates is None or max_updates > 3):
        raise ValueError('Engineering fitting is limited to at most 3 optimizer updates.')
    if not config.engineering and config.decisions < 2_097_152:
        raise ValueError('Scientific arms require at least 2,097,152 nonpadding events.')
    configure_runtime(config.seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    identity = identity_for(config)
    identity_sha = digest_json(identity)
    model = build_model(config.arm, FEATURE_DIM, HEAD_SIZES, config.seed, config.ff_width).to(device)
    model.train()
    optimizer = optimizer_for(model, config)
    state = None
    cursor = dict(next_episode=0, specs=None, offset=0, batch_digest=None)
    counters = dict(events=0, updates=0, episodes_started=0, seconds=0.,
        head_labels={name: 0 for name in HEAD_SIZES}, head_correct={name: 0 for name in HEAD_SIZES},
        corpus_batch_digests=[])
    if resume:
        ck = torch.load(resume, map_location='cpu', weights_only=False)
        if ck['identity_sha256'] != identity_sha or ck['identity'] != identity:
            raise ValueError('Checkpoint source/config/schema identity does not match this run.')
        if ck['runtime']['torch'] != torch.__version__:
            raise ValueError('Exact resume requires the same PyTorch version.')
        model.load_state_dict(ck['model'], strict=True)
        optimizer.load_state_dict(ck['optimizer'])
        state = state_map(ck['carried_state'], lambda t: t.to(device))
        cursor, counters = ck['cursor'], ck['counters']
        restore_rng(ck['rng'])
    runtime = dict(torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
        device=str(device), device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU engineering',
        deterministic_algorithms=True, full_precision='float32',
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    initial_seconds = counters['seconds']
    started = time.monotonic()
    batch = None
    if cursor['specs'] is not None:
        batch = make_batch(cursor['specs'], device)
        if batch[3] != cursor['batch_digest']:
            raise ValueError('Regenerated teacher episode bytes differ from checkpoint.')
    (output / 'configuration.json').write_text(json.dumps(dict(identity=identity,
        identity_sha256=identity_sha, architecture=model.architecture, runtime=runtime), indent=2) + '\n')
    logfile = output / 'progress.jsonl'
    last_loss = None
    stop_reason = 'exposure_complete'
    peak_carried = 0

    def checkpoint(complete=False):
        counters['seconds'] = initial_seconds + time.monotonic() - started
        payload = dict(format_version=1, identity=identity, identity_sha256=identity_sha,
            architecture=model.architecture, runtime=runtime, model=model.state_dict(),
            optimizer=optimizer.state_dict(), rng=rng_snapshot(),
            carried_state=state_map(state, lambda t: t.detach().cpu()), cursor=cursor,
            counters=counters, complete=complete,
            state_policy='full forward carry; detach only at optimizer/TBPTT boundaries; reset at independent episode batch',
            teacher_only=True, stop_reason=stop_reason)
        atomic_save(payload, output / 'latest.pt')
        if complete:
            atomic_save(payload, output / 'complete.pt')

    while counters['events'] < config.decisions:
        if time.monotonic() - started >= max_seconds:
            stop_reason = 'wall_time_soft_stop'
            break
        if max_updates is not None and counters['updates'] >= max_updates:
            stop_reason = 'engineering_update_limit' if config.engineering else 'requested_update_limit'
            break
        if batch is None:
            cursor['specs'] = [episode_spec(config, cursor['next_episode'] + index)
                               for index in range(config.batch_size)]
            cursor['next_episode'] += config.batch_size
            counters['episodes_started'] += config.batch_size
            cursor['offset'] = 0
            batch = make_batch(cursor['specs'], device)
            cursor['batch_digest'] = batch[3]
            counters['corpus_batch_digests'].append(batch[3])
            state = None
        x, y, valid, _, lengths = batch
        begin = cursor['offset']
        end = min(begin + config.tbptt, x.size(1))
        mask = valid[:, begin:end].clone()
        available = int(mask.sum())
        remaining = config.decisions - counters['events']
        if available > remaining:
            # All arms expose the same row-major prefix in the final chunk.
            allowed = mask.flatten().long().cumsum(0) <= remaining
            mask &= allowed.reshape_as(mask)
            available = remaining
        targets = {name: t[:, begin:end].masked_fill(~mask, -100) for name, t in y.items()}
        optimizer.zero_grad(set_to_none=True)
        logits, state = model(x[:, begin:end], state)
        loss, losses, labels, correct = supervised_loss(logits, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm, error_if_nonfinite=True)
        optimizer.step()
        state = detach_state(state)
        peak_carried = max(peak_carried, state_bytes(state) // config.batch_size)
        counters['events'] += available
        counters['updates'] += 1
        for name in HEAD_SIZES:
            counters['head_labels'][name] += int(labels[name])
            counters['head_correct'][name] += int(correct[name])
        cursor['offset'] = end
        if end == x.size(1):
            batch, state = None, None
            cursor.update(specs=None, offset=0, batch_digest=None)
        last_loss = float(loss.detach())
        if counters['updates'] == 1 or counters['updates'] % 25 == 0:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            line = dict(arm=config.arm, updates=counters['updates'], events=counters['events'],
                loss=last_loss, losses={k: float(v.detach()) for k, v in losses.items()},
                grad_norm=float(grad_norm), elapsed_seconds=initial_seconds + time.monotonic() - started)
            with logfile.open('a') as handle:
                handle.write(json.dumps(line) + '\n')
            print(json.dumps(line), flush=True)
        if counters['updates'] % checkpoint_every == 0:
            checkpoint()
    complete = counters['events'] == config.decisions and not config.engineering
    checkpoint(complete)
    result = dict(arm=config.arm, complete=complete, engineering_only=config.engineering,
        stop_reason=stop_reason, events=counters['events'], updates=counters['updates'],
        seconds=counters['seconds'], final_training_loss=last_loss,
        architecture=model.architecture, runtime=runtime, identity_sha256=identity_sha,
        teacher_forced_training_accuracy={k: counters['head_correct'][k] / max(1, v)
            for k, v in counters['head_labels'].items()}, head_labels=counters['head_labels'],
        corpus_sha256=digest_json(counters['corpus_batch_digests']),
        carried_tensor_bytes_per_session=peak_carried,
        peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
        scientific_agent_evaluation_performed=False)
    (output / 'training_result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return result


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=60601)
    p.add_argument('--decisions', type=int, default=2_097_152)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--tbptt', type=int, default=128)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--max-seconds', type=float, default=9000.)
    p.add_argument('--resume', type=Path)
    p.add_argument('--checkpoint-every', type=int, default=100)
    p.add_argument('--engineering', action='store_true')
    p.add_argument('--max-updates', type=int)
    p.add_argument('--train-families', type=int, nargs='+', default=[0, 1])
    p.add_argument('--train-delays', type=int, nargs='+', default=[0, 16, 64])
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    config = TrainConfig(args.arm, seed=args.seed, decisions=args.decisions,
        batch_size=args.batch_size, tbptt=args.tbptt,
        train_families=tuple(args.train_families), train_delays=tuple(args.train_delays),
        engineering=args.engineering)
    train(config, args.output, args.device, args.resume, args.max_seconds,
          args.checkpoint_every, args.max_updates)
