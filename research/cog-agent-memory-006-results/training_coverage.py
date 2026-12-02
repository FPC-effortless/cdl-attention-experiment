"""Data-only exact coverage of the frozen 006 training exposure.

No torch import, neural model, gradient, optimizer, or fitting is performed.
The batch schedule, digest order, chunk slicing, and final row-major valid mask
mirror frozen train.py; source fingerprints are checked before regeneration.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / 'cog_agent_memory_006'
WORKSPACE = HERE.parent
sys.path.insert(0, str(STUDY))
from environment import generate_teacher
from observations import HEAD_SIZES, OPERATIONS, ACTIONS, PHASES, EVENTS, SOURCES


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def episode_spec(config, ordinal):
    seed = config['data_seed'] + ordinal
    rng = np.random.default_rng(seed)
    return dict(seed=seed, delay=int(rng.choice(config['train_delays'])),
                family=int(rng.choice(config['train_families'])))


def counters():
    return {name: np.zeros(size, np.int64) for name, size in HEAD_SIZES.items()}


def add_counts(dest, labels, selection):
    for name, values in labels.items():
        chosen = values[selection]
        chosen = chosen[chosen >= 0]
        dest[name] += np.bincount(chosen, minlength=HEAD_SIZES[name])


def labeled(values):
    names = dict(operation=list(OPERATIONS), action=list(ACTIONS),
                 owner=[f'candidate_{i}' for i in range(4)],
                 payload=[f'candidate_{i}' for i in range(4)],
                 field=['policy', 'usage', 'task'])
    return {name: {label: int(count) for label, count in zip(names[name], counts)}
            for name, counts in values.items()}


def main():
    start = time.monotonic()
    manifest = json.loads((STUDY / 'STUDY_MANIFEST.json').read_text())
    config = manifest['training_configs'][0]
    for other in manifest['training_configs'][1:]:
        assert {k: v for k, v in other.items() if k != 'arm'} == {
            k: v for k, v in config.items() if k != 'arm'}
    frozen = json.loads((STUDY / 'launch/BUILD_RECEIPT.json').read_text())
    inputs = ['cog_agent_memory_006/train.py',
              'cog_agent_memory_006/environment.py',
              'cog_agent_memory_006/observations.py',
              'cog_agent_memory_006/STUDY_MANIFEST.json',
              'cog_agent_memory_006/PROTOCOL.md',
              'cog_agent_memory_005/records.py']
    source_hashes = {name: sha(WORKSPACE / name) for name in inputs}
    for name, actual in source_hashes.items():
        assert frozen['source_hashes'][name] == actual, name

    totals = counters()
    by_phase = {name: counters() for name in PHASES}
    by_event = {name: counters() for name in EVENTS}
    phase_events = Counter()
    event_events = Counter()
    source_events = Counter()
    generated_specs = []
    batch_digests = []
    episode_lengths = []
    episode_scored = []
    head_updates = {name: 0 for name in HEAD_SIZES}
    updates, scored, padded_forward_events, generated_events = 0, 0, 0, 0
    next_episode, final_cursor = 0, None
    first_batch_probe = None
    final_mask = None

    while scored < config['decisions']:
        specs = [episode_spec(config, next_episode + i)
                 for i in range(config['batch_size'])]
        next_episode += config['batch_size']
        episodes = [generate_teacher(**spec) for spec in specs]
        assert all(row[2]['strict_success'] == 1 for row in episodes)
        generated_specs.extend(specs)
        lengths = [len(row[0]) for row in episodes]
        episode_lengths.extend(lengths)
        generated_events += sum(lengths)
        max_length = max(lengths)
        features = np.zeros((len(episodes), max_length, episodes[0][0].shape[1]), np.float32)
        targets = {name: np.full(features.shape[:2], -100, np.int64) for name in HEAD_SIZES}
        valid = np.zeros(features.shape[:2], bool)
        digest = hashlib.sha256()
        for row, (x, y, _) in enumerate(episodes):
            features[row, :len(x)] = x
            valid[row, :len(x)] = True
            digest.update(np.ascontiguousarray(x).tobytes())
            for name in HEAD_SIZES:
                targets[name][row, :len(x)] = y[name]
                digest.update(np.ascontiguousarray(y[name]).tobytes())
        batch_digest = digest.hexdigest()
        batch_digests.append(batch_digest)
        if first_batch_probe is None:
            first_batch_probe = dict(specs=specs, lengths=lengths, digest=batch_digest)
        per_episode = np.zeros(len(episodes), np.int64)
        begin = 0
        while begin < max_length and scored < config['decisions']:
            end = min(begin + config['tbptt'], max_length)
            mask = valid[:, begin:end].copy()
            available = int(mask.sum())
            remaining = config['decisions'] - scored
            before_cut = available
            if available > remaining:
                allowed = np.cumsum(mask.ravel().astype(np.int64)) <= remaining
                mask &= allowed.reshape(mask.shape)
                available = remaining
                final_mask = dict(begin=begin, end=end,
                                  valid_before_budget_cut=before_cut,
                                  scored_after_budget_cut=available,
                                  per_row_scored=mask.sum(1).tolist())
            labels = {name: values[:, begin:end] for name, values in targets.items()}
            x = features[:, begin:end]
            phases = x[..., :4].argmax(-1)
            sources = x[..., 4:9].argmax(-1)
            events = x[..., 9:15].argmax(-1)
            add_counts(totals, labels, mask)
            for name in HEAD_SIZES:
                head_updates[name] += int(np.any(labels[name][mask] >= 0))
            for index, name in enumerate(PHASES):
                chosen = mask & (phases == index)
                phase_events[name] += int(chosen.sum())
                add_counts(by_phase[name], labels, chosen)
            for index, name in enumerate(EVENTS):
                chosen = mask & (events == index)
                event_events[name] += int(chosen.sum())
                add_counts(by_event[name], labels, chosen)
            for index, name in enumerate(SOURCES):
                source_events[name] += int((mask & (sources == index)).sum())
            per_episode += mask.sum(1)
            scored += available
            updates += 1
            padded_forward_events += len(episodes) * (end - begin)
            begin = end
        episode_scored.extend(per_episode.tolist())
        final_cursor = dict(next_episode=next_episode,
                            specs=None if begin == max_length else specs,
                            offset=0 if begin == max_length else begin,
                            batch_digest=None if begin == max_length else batch_digest)
        if len(batch_digests) % 25 == 0:
            print(json.dumps(dict(data_audit=True, batches=len(batch_digests),
                                  scored_events=scored, seconds=time.monotonic()-start)), flush=True)

    assert scored == config['decisions']
    assert sum(phase_events.values()) == scored
    assert sum(event_events.values()) == scored
    assert sum(source_events.values()) == scored
    assert sum(episode_scored) == scored
    head_labels = {name: int(values.sum()) for name, values in totals.items()}
    for name in HEAD_SIZES:
        assert sum(int(by_phase[p][name].sum()) for p in PHASES) == head_labels[name]
        assert sum(int(by_event[e][name].sum()) for e in EVENTS) == head_labels[name]
    result = dict(
        study='COG-Agent-Memory-006', audit='exact_fixed_training_target_coverage',
        complete=True, data_only=True, neural_models_constructed=0,
        optimizer_updates_performed=0, scientific_fits=0,
        source_hashes=source_hashes, audit_script_sha256=sha(__file__),
        numpy=np.__version__, python=platform.python_version(), seconds=time.monotonic()-start,
        training_configuration=config,
        shared_arms=[row['arm'] for row in manifest['training_configs']],
        scored_nonpadding_events=scored,
        expected_optimizer_chunk_updates=updates,
        episode_batches=len(batch_digests), episodes_generated=len(generated_specs),
        generated_nonpadding_events=generated_events,
        episodes_fully_scored=sum(a == b for a, b in zip(episode_scored, episode_lengths)),
        episodes_partially_scored=sum(0 < a < b for a, b in zip(episode_scored, episode_lengths)),
        episodes_not_scored=sum(a == 0 for a in episode_scored),
        generated_episode_length_min=min(episode_lengths), generated_episode_length_max=max(episode_lengths),
        padded_forward_positions=padded_forward_events,
        head_labels=head_labels, head_ignored={name: scored - count for name, count in head_labels.items()},
        head_class_counts=labeled(totals),
        phase_event_counts=dict(phase_events),
        phase_head_class_counts={phase: labeled(values) for phase, values in by_phase.items()},
        event_type_counts=dict(event_events),
        event_type_head_class_counts={event: labeled(values) for event, values in by_event.items()},
        source_event_counts=dict(source_events), updates_with_positive_head_labels=head_updates,
        generated_episode_mix=dict(Counter(f"family={s['family']},delay={s['delay']}" for s in generated_specs)),
        corpus_batch_digests=batch_digests, corpus_sha256=digest_json(batch_digests),
        episode_specs_sha256=digest_json(generated_specs),
        first_batch=first_batch_probe, final_cursor=final_cursor, final_budget_mask=final_mask,
        interpretation=[
            'Exact target coverage is not learned accuracy or evidence of completed remote training.',
            'Compare corpus_sha256, head_labels, expected_optimizer_chunk_updates, and final_cursor with returned checkpoints.',
            'The final budget cut scores the row-major valid prefix exactly as frozen train.py; generated and padded positions are reported separately.',
            'The batch digest includes each full generated episode even when the last batch is only partially scored, matching train.py.',
            'Neither clarify class has positive supervision; this task distribution cannot establish trained clarification or controlled abstention.'
        ])
    output = HERE / 'TRAINING_COVERAGE.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in (
        'complete','scored_nonpadding_events','expected_optimizer_chunk_updates',
        'episode_batches','episodes_generated','head_labels','head_class_counts',
        'phase_event_counts','corpus_sha256','seconds')}), flush=True)


if __name__ == '__main__':
    main()
