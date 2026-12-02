"""Gated held-out evaluation on controller-owned record and action trajectories."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from models import ARMS, build_model, detach_state, greedy, reset_state_rows, state_bytes
from train import TrainConfig, configure_runtime, digest_json, identity_for, make_batch


def frozen_panel(panel='final', sessions_per_delay=16, delays=(0, 64, 256)):
    if panel not in ('development', 'final'):
        raise ValueError(panel)
    base, family = (606_023_000, 2) if panel == 'development' else (606_034_000, 3)
    return [dict(seed=base + 10000 * group + index, delay=int(delay), family=family)
        for group, delay in enumerate(delays) for index in range(sessions_per_delay)]


def load_qualified(path, device, engineering=False):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if not engineering and (not ck['complete'] or ck['identity']['config']['engineering']):
        raise ValueError(f'Incomplete or engineering checkpoint cannot enter held-out testing: {path}')
    config = TrainConfig(**ck['identity']['config'])
    if ck['identity_sha256'] != digest_json(identity_for(config)):
        raise ValueError(f'Source/config/schema changed since fitting: {path}')
    from observations import FEATURE_DIM, HEAD_SIZES
    configure_runtime(config.seed)
    model = build_model(config.arm, FEATURE_DIM, HEAD_SIZES, config.seed, config.ff_width).to(device)
    model.load_state_dict(ck['model'], strict=True)
    model.eval()
    return model, ck


def verify_comparison(checkpoints):
    if sorted(ck['identity']['config']['arm'] for ck in checkpoints) != sorted(ARMS):
        raise ValueError('Final panel requires exactly one completed checkpoint of each preregistered arm.')
    configurations, corpora, exposures = [], [], []
    for ck in checkpoints:
        if not ck['complete']:
            raise ValueError('Held-out panel remains closed until every arm completes.')
        config = dict(ck['identity']['config'])
        config.pop('arm')
        configurations.append(config)
        corpora.append(digest_json(ck['counters']['corpus_batch_digests']))
        exposures.append(ck['counters']['events'])
    if not all(c == configurations[0] for c in configurations):
        raise ValueError('Arms do not share the same training recipe/exposure.')
    if len(set(corpora)) != 1 or len(set(exposures)) != 1:
        raise ValueError('Training corpus order/exposure differs across arms.')
    return dict(training_events_per_arm=exposures[0], corpus_sha256=corpora[0],
        all_arms_complete=True, all_active_parameters_match_within_five_percent=True)


@torch.inference_mode()
def teacher_accuracy(model, specs, device, batch_size=16, chunk=128):
    from observations import HEAD_SIZES
    counts = {name: 0 for name in HEAD_SIZES}
    correct = dict(counts)
    event_count = 0
    for start in range(0, len(specs), batch_size):
        x, targets, valid, _, _ = make_batch(specs[start:start+batch_size], device)
        state = None
        event_count += int(valid.sum())
        for offset in range(0, x.size(1), chunk):
            end = offset + chunk
            logits, state = model(x[:, offset:end], state)
            for name, scores in logits.items():
                target = targets[name][:, offset:end]
                active = target != -100
                counts[name] += int(active.sum())
                correct[name] += int(((scores.argmax(-1) == target) & active).sum())
    return dict(mode='teacher_forced_heldout_local_choices', events=event_count,
        labels=counts, correct=correct,
        accuracy={k: correct[k]/max(1, counts[k]) for k in counts})


@torch.inference_mode()
def closed_loop(model, specs, device, batch_size=16, intervention='none', deadline=None):
    from environment import TrackB1Env
    from observations import FEATURE_DIM, HEAD_SIZES
    if intervention not in ('none', 'reset_at_query', 'reset_every_event'):
        raise ValueError(intervention)
    rows = []
    started = time.monotonic()
    compute_steps, actual_steps, peak_state = 0, 0, 0
    incomplete = False
    for start in range(0, len(specs), batch_size):
        group = specs[start:start+batch_size]
        envs = [TrackB1Env(**spec) for spec in group]
        state = None
        while any(not env.done for env in envs):
            if deadline is not None and time.monotonic() >= deadline:
                incomplete = True
                break
            if intervention == 'reset_every_event':
                state = None
            elif intervention == 'reset_at_query':
                resets = torch.tensor([env.is_query_start for env in envs], device=device)
                state = reset_state_rows(state, resets, model.arm)
            features = np.stack([env.observe() if not env.done else np.zeros(FEATURE_DIM, np.float32)
                                 for env in envs])
            logits, state = model(torch.from_numpy(features).to(device).unsqueeze(1), state)
            # One device synchronization for all five categorical choices.
            chosen = torch.stack([logits[name][:, 0].argmax(-1) for name in HEAD_SIZES], -1).cpu().tolist()
            for env, choices in zip(envs, chosen):
                if not env.done:
                    env.step(dict(zip(HEAD_SIZES, choices)))
                    actual_steps += 1
            compute_steps += len(envs)
            peak_state = max(peak_state, state_bytes(state)//len(envs))
        for env, spec in zip(envs, group):
            if env.done:
                rows.append(dict(spec=spec, metrics=env.metrics()))
        if incomplete:
            break
    seconds = time.monotonic() - started
    numeric = sorted(set().union(*(row['metrics'].keys() for row in rows))) if rows else []
    totals = {name: sum(float(row['metrics'][name]) for row in rows
                      if isinstance(row['metrics'].get(name), (bool, int, float, np.number)))
              for name in numeric}
    return dict(mode='closed_loop_own_choices', intervention=intervention, complete=not incomplete,
        sessions_requested=len(specs), sessions_completed=len(rows),
        task_success_rate=totals.get('task_success', 0)/max(1, len(rows)),
        strict_session_success_rate=totals.get('strict_success', 0)/max(1, len(rows)),
        totals=totals, seconds=seconds, actual_decision_steps=actual_steps,
        padded_compute_steps=compute_steps, carried_tensor_bytes_per_session=peak_state,
        sessions_per_second=len(rows)/max(seconds, 1e-9),
        seconds_per_task_success=seconds/totals['task_success'] if totals.get('task_success', 0) else None,
        rows=rows)


@torch.inference_mode()
def profile_controller(model, device, batch_size=16):
    """Small fixed-shape tensor benchmark, separate from end-to-end rollout time."""
    from observations import FEATURE_DIM
    if device.type != 'cuda':
        return dict(scientific_profile=False, reason='CPU engineering run')
    torch.cuda.synchronize(device)
    generator = torch.Generator(device=device).manual_seed(6006)
    rows = []
    for length in (32, 128, 512):
        features = torch.randn(batch_size, length, FEATURE_DIM, device=device, generator=generator)
        for _ in range(2):
            model(features)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(5):
            started = time.monotonic()
            model(features)
            torch.cuda.synchronize(device)
            times.append(time.monotonic()-started)
        rows.append(dict(batch_size=batch_size, events=length,
            median_seconds=float(np.median(times)), times_seconds=times,
            peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(device)))
    feature = torch.randn(batch_size, 1, FEATURE_DIM, device=device, generator=generator)
    _, state = model(feature)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    for _ in range(128):
        _, state = model(feature, state)
    torch.cuda.synchronize(device)
    elapsed = time.monotonic()-started
    return dict(scientific_profile=True, device=torch.cuda.get_device_name(device),
        prefill=rows, decode_batch_size=batch_size, decode_steps=128,
        mean_decode_batch_seconds=elapsed/128,
        mean_decode_seconds_per_event=elapsed/(128*batch_size),
        decode_peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(device),
        carried_tensor_bytes_per_session=state_bytes(state)//batch_size,
        scope='float32 controller tensors only; external record/observation/Python costs are included separately in closed-loop wall time',
        not_a_general_serving_benchmark=True)


def merge_cells(cells, requested):
    rows = [row for cell in cells for row in cell['rows']]
    totals = {}
    for cell in cells:
        for key, value in cell['totals'].items():
            totals[key] = totals.get(key, 0.) + value
    seconds = sum(cell['seconds'] for cell in cells)
    return dict(complete=len(rows)==requested, sessions_requested=requested,
        sessions_completed=len(rows), task_success_rate=totals.get('task_success',0)/max(1,len(rows)),
        strict_session_success_rate=totals.get('strict_success',0)/max(1,len(rows)),
        totals=totals, seconds=seconds,
        actual_decision_steps=sum(c['actual_decision_steps'] for c in cells),
        padded_compute_steps=sum(c['padded_compute_steps'] for c in cells),
        carried_tensor_bytes_per_session=max((c['carried_tensor_bytes_per_session'] for c in cells),default=0),
        seconds_per_task_success=seconds/totals['task_success'] if totals.get('task_success',0) else None,
        by_delay={str(c['delay']):{k:v for k,v in c.items() if k!='rows'} for c in cells}, rows=rows)


def evaluate(paths, output, device='cuda:0', panel='final', batch_size=16,
             sessions_per_delay=16, delays=(0, 64, 256, 1024, 4096), max_seconds=9000., engineering=False):
    device = torch.device(device)
    if device.type != 'cuda' and not engineering:
        raise RuntimeError('Scientific rollout profiling requires CUDA; CPU is engineering-only.')
    checkpoints = [torch.load(path, map_location='cpu', weights_only=False) for path in paths]
    comparison = verify_comparison(checkpoints) if not engineering else dict(engineering_only=True)
    if panel == 'final' and not engineering:
        frozen = checkpoints[0]['identity']['config']
        if (tuple(delays) != tuple(frozen['final_delays']) or
            sessions_per_delay != frozen['final_sessions_per_delay'] or
            frozen['final_panel_seed'] != 606_034_000):
            raise ValueError('Final panel must match the settings frozen before training.')
    specs = frozen_panel(panel, sessions_per_delay, delays)
    manifest = dict(panel=panel, specs=specs, panel_sha256=digest_json(specs),
        final_panel_opened_only_after_all_arms_complete=not engineering,
        engineering_only=engineering,
        selection_policy='fixed recipe, no checkpoint selection, no final-panel tuning',
        units='structured observation/control steps, not text tokens',
        recurrent_reset_interpretation='durable records retained; reset before first prescribed read of each query')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'panel_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    deadline = time.monotonic() + max_seconds
    results = dict(protocol='cog-agent-memory-006-v1', comparison=comparison,
        manifest=manifest, arms={}, complete=True,
        evaluate_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        statistical_scope='one training seed; no multi-seed robustness claim')
    for path in paths:
        if time.monotonic() >= deadline:
            results['complete'] = False
            break
        model, ck = load_qualified(path, device, engineering)
        arm = model.arm
        result = dict(architecture=model.architecture, checkpoint_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            fit_identity_sha256=ck['identity_sha256'], closed_loop={})
        result['controller_profile'] = profile_controller(model, device, batch_size)
        # Teacher exposure is measured separately and never repairs own-choice rollouts.
        short_specs = [s for s in specs if s['delay'] == min(delays)]
        result['teacher_forced'] = teacher_accuracy(model, short_specs, device, batch_size)
        for intervention in ('none', 'reset_at_query') if arm != 'mlp' else ('none',):
            cells = []
            for delay in delays:
                cell_specs = [s for s in specs if s['delay']==delay]
                cell = closed_loop(model, cell_specs, device, batch_size, intervention, deadline)
                cell['delay'] = delay
                cells.append(cell)
                (output/f'{arm}_{intervention}_delay{delay}.json').write_text(json.dumps(cell,indent=2)+'\n')
                print(json.dumps(dict(arm=arm, intervention=intervention, delay=delay,
                    complete=cell['complete'], sessions_completed=cell['sessions_completed'],
                    strict_success=cell['strict_session_success_rate'], task_success=cell['task_success_rate'],
                    seconds=cell['seconds'])),flush=True)
                if not cell['complete']:
                    results['complete'] = False
                    break
            result['closed_loop'][intervention] = merge_cells(cells,len(specs))
            (output / f'{arm}_evaluation.json').write_text(json.dumps(result, indent=2)+'\n')
            if not results['complete']:
                break
        results['arms'][arm] = result
        (output / f'{arm}_evaluation.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(dict(arm=arm, evaluation_complete=results['complete'],
            outcomes={name: {k:v for k,v in value.items() if k != 'rows'}
                      for name, value in result['closed_loop'].items()})), flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if len(results['arms']) != len(paths):
        results['complete'] = False
    (output / 'evaluation_results.json').write_text(json.dumps(results, indent=2)+'\n')
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--panel', choices=('development', 'final'), default='final')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--sessions-per-delay', type=int, default=16)
    p.add_argument('--delays', type=int, nargs='+', default=[0,64,256,1024,4096])
    p.add_argument('--max-seconds', type=float, default=9000.)
    p.add_argument('--engineering', action='store_true')
    args = p.parse_args()
    evaluate(args.checkpoints, args.output, args.device, args.panel, args.batch_size,
        args.sessions_per_delay, tuple(args.delays), args.max_seconds, args.engineering)
