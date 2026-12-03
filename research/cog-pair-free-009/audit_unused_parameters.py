"""Reproduce the factory parameter count and unused-row perturbation inspection.

This is a tiny CPU source/implementation check, not a training experiment.
The checkpoint bytes and frozen model source are never changed.
"""
from pathlib import Path
import sys
import json
import torch
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'cog_agent_memory_006'))
from models import build_model, parameter_count
from observations import FEATURE_DIM, HEAD_SIZES


def main():
    torch.set_num_threads(1)
    model = build_model('cog', FEATURE_DIM, HEAD_SIZES, 60601).eval()
    rows = []
    for index, block in enumerate(model.blocks):
        for name in ('address', 'readaddr'):
            layer = getattr(block, name)
            rows.append(dict(block=index, projection=name, input_width=layer.in_features,
                             output_width=layer.out_features, discarded_rows=8,
                             unused_weight_parameters=layer.weight[:8].numel(),
                             unused_bias_parameters=layer.bias[:8].numel()))
    nominal = parameter_count(model)
    unused = sum(x['unused_weight_parameters']+x['unused_bias_parameters'] for x in rows)
    gru = build_model('gru', FEATURE_DIM, HEAD_SIZES, 60601).eval()
    ng = parameter_count(gru)
    checkpoint_path = ROOT/'cog_agent_memory_006/remote_output/cog-agent-memory-006/fits/cog/complete.pt'
    expected = json.loads((ROOT/'cog_agent_memory_008/launch/BASELINE_CHECKPOINTS.json').read_text())
    checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    assert checkpoint_sha == expected['checkpoints']['cog']['sha256']
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    generator = torch.Generator().manual_seed(91041)
    features = torch.randn(2, 7, FEATURE_DIM, generator=generator)
    with torch.inference_mode():
        before, state_before = model(features)
        for block in model.blocks:
            for name in ('address', 'readaddr'):
                layer = getattr(block, name)
                layer.weight[:8].add_(7.)
                layer.bias[:8].sub_(11.)
        after, state_after = model(features)
        def leaves(value):
            if isinstance(value, torch.Tensor):
                yield value
            else:
                for part in value:
                    yield from leaves(part)
        exact_heads = {name:torch.equal(before[name], after[name]) for name in before}
        exact_state = all(torch.equal(a, b) for a, b in zip(leaves(state_before), leaves(state_after)))
        assert all(exact_heads.values()) and exact_state
    report = dict(nominal_cog_parameters=nominal, structurally_unused_parameters=unused,
                  operational_cog_parameters_assuming_no_other_dead_parameters=nominal-unused,
                  nominal_gru_parameters=ng, nominal_cog_minus_gru=nominal-ng,
                  operational_cog_minus_gru=nominal-unused-ng,
                  operational_cog_percent_smaller_than_gru=100*(ng-(nominal-unused))/ng,
                  unused_percent_of_nominal_cog=100*unused/nominal, projection_rows=rows,
                  trained_checkpoint_sha256=checkpoint_sha,
                  deterministic_parameter_perturbation_check=dict(seed=91041, shape=list(features.shape),
                      unused_weights_added=7., unused_biases_subtracted=11.,
                      head_logits_bitwise_unchanged=exact_heads, carried_state_bitwise_unchanged=exact_state),
                  device='CPU', optimizer_updates=0, scientific_model_fits=0,
                  scope='source/factory parameter accounting and one deterministic unused-row intervention; no accuracy/performance claim')
    (Path(__file__).parent/'UNUSED_PROJECTION_PARAMETERS.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
