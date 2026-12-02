"""Checkpoint-backed state ownership checks; no timing or quality experiments."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
REFERENCE = next((ROOT.parent / name for name in ('cog040_native_sparse_impl', 'cog-native-sparse-001')
                  if (ROOT.parent / name / 'checkpoint_adapter.py').is_file()), None)
if REFERENCE is None:
    raise ImportError('Expected sibling cog040_native_sparse_impl or cog-native-sparse-001 reference')
sys.path.insert(0, str(REFERENCE))
from checkpoint_adapter import DEFAULT_CHECKPOINT, hidden, leaves, load_reference, state_bytes
from state_compaction import compact_state


def same(a, b):
    if isinstance(a, torch.Tensor):
        return (isinstance(b, torch.Tensor) and a.shape == b.shape
                and a.dtype == b.dtype and a.device == b.device and torch.equal(a, b))
    if isinstance(a, (tuple, list)):
        return (type(a) is type(b) and len(a) == len(b)
                and all(same(x, y) for x, y in zip(a, b)))
    return type(a) is type(b) and a == b


def serialized(state):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    size = buffer.tell()
    buffer.seek(0)
    restored = torch.load(buffer, map_location='cpu', weights_only=True)
    return size, restored


def unit_checks():
    source = torch.arange(48., dtype=torch.float64).reshape(4, 12).requires_grad_()
    view = source[:, -2:]
    tight = torch.arange(5.)
    state = ([view, view, tight], (None, 2, 'same'))
    compact = compact_state(state)
    assert same(state, compact)
    assert compact[0][0] is compact[0][1]
    assert compact[0][2] is tight
    assert compact[0][0].is_contiguous()
    assert compact[0][0].untyped_storage().nbytes() == 8 * 8
    assert compact[0][0].requires_grad and compact[0][0].grad_fn is not None
    direct_gradient = torch.autograd.grad(view.square().sum(), source, retain_graph=True)[0]
    compact_gradient = torch.autograd.grad(compact[0][0].square().sum(), source)[0]
    assert torch.equal(direct_gradient, compact_gradient)
    # An empty slice should stop retaining the nonempty source allocation.
    empty = source[:0]
    compact_empty = compact_state(empty)
    assert torch.equal(empty, compact_empty)
    assert compact_empty.untyped_storage().nbytes() == 0
    return dict(structure_values_dtype_device_preserved=True,
                identical_tensor_reference_memoized=True,
                already_tight_tensor_object_reused=True,
                autograd_gradient_bitwise_equal=True,
                empty_view_compacted=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(40042)
    basics = unit_checks()
    model, receipt = load_reference(args.checkpoint)
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in (1, 3):
            for length in (1, 32, 64, 65, 128, 137):
                gen = torch.Generator().manual_seed(40042 + 1000 * batch + length)
                tokens = torch.randint(0, 50257, (batch, length), generator=gen)
                suffix = torch.randint(0, 50257, (batch, 3), generator=gen)
                _, original = hidden(model, tokens)
                compact = compact_state(original)
                assert same(original, compact)
                original_bytes, compact_bytes = state_bytes(original), state_bytes(compact)
                assert original_bytes['logical_bytes'] == compact_bytes['logical_bytes']
                assert compact_bytes['unique_backing_storage_bytes'] == compact_bytes['logical_bytes']
                original_serialized, original_roundtrip = serialized(original)
                compact_serialized, compact_roundtrip = serialized(compact)
                assert same(original, original_roundtrip)
                assert same(compact, compact_roundtrip)
                assert compact_serialized <= original_serialized
                z_original, s_original = model(suffix, state=original, carry=True)
                z_compact, s_compact = model(suffix, state=compact, carry=True)
                z_restore, s_restore = model(suffix, state=compact_roundtrip, carry=True)
                assert torch.equal(z_original, z_compact)
                assert torch.equal(z_original, z_restore)
                assert same(s_original, s_compact) and same(s_original, s_restore)
                count = sum(old is not new for old, new in zip(leaves(original), leaves(compact)))
                row = dict(batch=batch, prefill_tokens=length, resumed_tokens=3,
                           original_state=original_bytes, compact_state=compact_bytes,
                           tensors_cloned=count,
                           original_serialized_bytes=original_serialized,
                           compact_serialized_bytes=compact_serialized,
                           state_values_bitwise_equal=True, resumed_logits_bitwise_equal=True,
                           resumed_state_bitwise_equal=True, restored_resume_bitwise_equal=True)
                rows.append(row)
    result = dict(passed=True, engineering_only=True, scientific_fits=0, optimizer_updates=0,
                  torch=str(torch.__version__), checkpoint=receipt,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  module_sha256=hashlib.sha256((ROOT/'state_compaction.py').read_bytes()).hexdigest(),
                  unit_checks=basics, checkpoint_cases=rows,
                  metric='unique backing storage reachable through returned carried state tensors; not process peak',
                  limits=['Old state/backing storage is released only after all other references are discarded.',
                          'Cloning temporarily allocates the compact copy while the original is live.',
                          'Preserving autograd does not release tensors saved by upstream training operations.',
                          'Distinct overlapping tensor views need not retain shared-storage alias relations.',
                          'No state padding removal, model-weight changes, optimizer updates or quality evaluation.'])
    (ROOT/'state_compaction_results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'passed':True,'unit_checks':basics,'checkpoint_cases':rows}, indent=2))


if __name__ == '__main__':
    main()
