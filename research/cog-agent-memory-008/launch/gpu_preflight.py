"""Validate frozen inputs and loss gradients; no optimizer or future episodes."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'cog_agent_memory_008'))
from baseline import training, observations
from train_repair import validate_recipe
from losses import supervised_loss, phase_masks


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(input_root, output, device, engineering=False):
    if not engineering and (not torch.cuda.is_available() or torch.device(device).type != 'cuda'):
        raise RuntimeError('GPU preflight requires CUDA; no CPU fallback')
    if engineering and torch.device(device).type != 'cpu':
        raise RuntimeError('This engineering-only path is explicitly CPU')
    manifest = json.loads((Path(__file__).parent / 'BASELINE_CHECKPOINTS.json').read_text())
    found, checkpoints = {}, {}
    for arm, spec in manifest['checkpoints'].items():
        matches = [p for p in Path(input_root).rglob('complete.pt')
                   if p.parent.name == arm and sha(p) == spec['sha256']]
        if len(matches) != 1:
            raise RuntimeError(f'Expected one exact prior {arm} checkpoint; found {len(matches)}')
        found[arm] = str(matches[0])
        checkpoint = torch.load(matches[0], map_location='cpu', weights_only=False)
        config = training.TrainConfig(**checkpoint['identity']['config'])
        validate_recipe(config)
        if config.arm != arm or not checkpoint['complete']:
            raise RuntimeError('Original checkpoint arm/completion mismatch')
        if checkpoint['counters']['events'] != 2097152 or checkpoint['counters']['updates'] != 1706:
            raise RuntimeError('Original checkpoint exposure mismatch')
        expected = training.identity_for(config)
        if checkpoint['identity'] != expected or checkpoint['identity_sha256'] != training.digest_json(expected):
            raise RuntimeError('Original checkpoint source/config identity mismatch')
        if training.digest_json(checkpoint['counters']['corpus_batch_digests']) != '0f8f01004f48a7184977c4d76ff5692af44b2456ada3c65a1b0367a321ad82a2':
            raise RuntimeError('Original checkpoint corpus digest mismatch')
        checkpoints[arm] = checkpoint
    keys = ('torch', 'numpy', 'cuda', 'cudnn', 'device_name')
    current = dict(torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                   cudnn=torch.backends.cudnn.version(),
                   device_name='CPU engineering' if engineering else torch.cuda.get_device_name(device))
    old = {arm: {key: ck['runtime'][key] for key in keys} for arm, ck in checkpoints.items()}
    reuse = not engineering and all(value == current for value in old.values())
    # A nonuniform fixture validates the declared formula, weighted total and
    # all logit gradients on this GPU, without optimizing any model parameter.
    generator = torch.Generator(device=device).manual_seed(8008)
    fixtures = []
    for copies, actions in ((9, 3), (7, 0), (0, 5), (0, 0)):
        count = copies + actions + 2
        x = torch.zeros(2, count, observations.FEATURE_DIM, device=device, dtype=torch.float64)
        x[:, :copies, 0] = 1
        x[:, copies:copies+actions, 2] = 1
        scores = {name: torch.randn(2, count, size, generator=generator, device=device,
                                   dtype=torch.float64, requires_grad=True)
                  for name, size in observations.HEAD_SIZES.items()}
        target = {name: torch.randint(size, (2, count), generator=generator, device=device)
                  for name, size in observations.HEAD_SIZES.items()}
        target['payload'][:, -2:] = -100
        other = {name: value.detach().clone().requires_grad_() for name, value in scores.items()}
        weights = {name: (index+1)/3 for index, name in enumerate(scores)}
        actual = supervised_loss(scores, target, phase_masks(x), weights=weights)[0]
        expected_terms = {}
        for name, z in other.items():
            raw = F.cross_entropy(z.flatten(0, 1), target[name].flatten(),
                                  ignore_index=-100, reduction='none').view(2, count)
            active = target[name] != -100
            if name == 'payload':
                expected_terms[name] = .5 * raw[:, :copies].sum()/max(1, 2*copies)
                expected_terms[name] += .5 * raw[:, copies:copies+actions].sum()/max(1, 2*actions)
            else:
                expected_terms[name] = raw.sum()/active.sum().clamp_min(1)
        expected_loss = sum(weights[name]*value for name, value in expected_terms.items())
        torch.testing.assert_close(actual, expected_loss, rtol=1e-12, atol=1e-12)
        actual.backward(); expected_loss.backward()
        maximum = 0.
        for name in scores:
            torch.testing.assert_close(scores[name].grad, other[name].grad, rtol=1e-12, atol=1e-12)
            maximum = max(maximum, float((scores[name].grad-other[name].grad).abs().max()))
        fixtures.append(dict(copy_labels=2*copies, action_labels=2*actions, max_gradient_error=maximum))
    result = dict(passed=True, engineering_only=engineering, optimizer_updates=0, future_panel_observations_generated=0,
                  baseline_paths=found, baseline_sha256={a: s['sha256'] for a, s in manifest['checkpoints'].items()},
                  current_runtime=current, original_runtime=old, reuse_original_controls=reuse,
                  fallback='rerun both original-loss arms from scratch' if not reuse else None,
                  unequal_logit_weighted_gradient_fixtures=fixtures)
    Path(output).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-root', default='/kaggle/input')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--engineering', action='store_true')
    args = parser.parse_args()
    run(args.input_root, args.output, args.device, args.engineering)
