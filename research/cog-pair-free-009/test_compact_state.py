"""Actual trained-controller state storage and exact continuation checks."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'cog_agent_memory_006'))
from models import build_model, state_map
from observations import FEATURE_DIM, HEAD_SIZES
from cog_pair_free_009.compact_state import compact_state, state_storage


def main():
    torch.set_num_threads(1)
    checkpoint = ROOT/'cog_agent_memory_006/remote_output/cog-agent-memory-006/fits/cog/complete.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == '28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273'
    trained = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = build_model('cog', FEATURE_DIM, HEAD_SIZES, 60601, 256).eval()
    model.load_state_dict(trained['model'], strict=True)
    rows = []
    with torch.inference_mode():
        for batch in (1, 16):
            for length in (1, 33, 64, 65, 128, 512):
                x = torch.randn(batch, length+4, FEATURE_DIM,
                                generator=torch.Generator().manual_seed(90100+batch+length))
                _, state = model(x[:, :length])
                before = state_storage(state)
                tick = time.perf_counter()
                packed = compact_state(state)
                seconds = time.perf_counter()-tick
                after = state_storage(packed)
                assert before['logical_bytes'] == after['logical_bytes'] == batch*8704
                assert after['unique_backing_bytes'] == after['logical_bytes']
                left, right = [], []
                state_map(state, lambda value: left.append(value))
                state_map(packed, lambda value: right.append(value))
                assert all(torch.equal(a, b) for a, b in zip(left, right))
                # Same input and trained weights, with compact vs original state.
                original_out, original_next = model(x[:, length:], state)
                compact_out, compact_next = model(x[:, length:], packed)
                assert all(torch.equal(original_out[key], compact_out[key]) for key in original_out)
                left, right = [], []
                state_map(original_next, lambda value: left.append(value))
                state_map(compact_next, lambda value: right.append(value))
                assert all(torch.equal(a, b) for a, b in zip(left, right))
                rows.append(dict(batch=batch, prefix_length=length, before=before, after=after,
                                 continuation_logits_and_state_bitwise_equal=True,
                                 one_observed_compaction_seconds=seconds,
                                 timing_claim='diagnostic only; not a benchmark'))
    result = dict(passed=True, cases=len(rows), dtype='float32', device='CPU',
                  optimizer_updates=0, task_evaluation=False, cuda_execution=False, rows=rows)
    (Path(__file__).parent/'COMPACT_STATE_CHECKS.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'passed':True,'cases':len(rows),'512event_per_stream_before':rows[-1]['before']['unique_backing_bytes']//16,
                      '512event_per_stream_after':rows[-1]['after']['unique_backing_bytes']//16}))


if __name__ == '__main__':
    main()
