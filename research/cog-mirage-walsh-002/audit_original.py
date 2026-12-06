"""Independent PR167 operator/control audit; random inputs are engineering only."""
import importlib.util
import json
import math
import sys
from pathlib import Path
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('walsh_campaign', ROOT / 'research/cog-mirage-walsh-001/train.py')
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)
torch.set_num_threads(1)
torch.manual_seed(72851)
records = []

def report(name, observed, ref, atol=2e-11, rtol=2e-10):
    error = float((observed - ref).detach().abs().max())
    passed = torch.allclose(observed, ref, atol=atol, rtol=rtol)
    records.append(dict(name=name, passed=passed, max_abs=error, atol=atol, rtol=rtol))

def matrix(d, dtype):
    q = d.bit_length() - 1
    a = []
    for j in range(d):
        gray = j ^ (j >> 1)
        reverse = sum(((gray >> b) & 1) << (q - 1 - b) for b in range(q))
        a.append([(-1.0 if (reverse & i).bit_count() % 2 else 1.0) / math.sqrt(d) for i in range(d)])
    return torch.tensor(a, dtype=dtype)

def band_reference(x, w):
    d, k = w.shape
    radius = k // 2
    ys = []
    for j in range(d):
        terms = [x[..., j + t - radius] * w[j, t] for t in range(k) if 0 <= j + t - radius < d]
        ys.append(sum(terms))
    return torch.stack(ys, dim=-1)

for dtype in (torch.float32, torch.float64):
    atol, rtol = (2e-5, 3e-5) if dtype == torch.float32 else (2e-11, 2e-10)
    for d, k in ((2, 1), (8, 3), (128, 17)):
        x = torch.randn(2, 3, d, dtype=dtype, requires_grad=True)
        w = matrix(d, dtype)
        report(f'walsh_matrix:{dtype}:{d}', exp.walsh(x), x @ w.T, atol, rtol)
        report(f'walsh_inverse:{dtype}:{d}', exp.walsh(exp.walsh(x)), x, atol, rtol)
        b = exp.Band(d, k).to(dtype)
        report(f'band_forward:{dtype}:{d}', b(x), band_reference(x, b.w), atol, rtol)
        for transformed in (False, True):
            layer = exp.BandedGLU(d, k, transformed).to(dtype)
            y = layer(x)
            u = x @ w.T if transformed else x
            hidden = F.gelu(band_reference(u, layer.g.w) + layer.bias, approximate='tanh') * band_reference(u, layer.v.w)
            expected = band_reference(hidden, layer.o.w)
            if transformed:
                expected = expected @ w.T
            report(f'mixer_forward:{dtype}:{d}:{transformed}', y, expected, atol, rtol)
            tangent = torch.randn_like(y)
            parameters = [x, *layer.parameters()]
            grad = torch.autograd.grad((y * tangent).sum(), parameters, retain_graph=True)
            grad_ref = torch.autograd.grad((expected * tangent).sum(), parameters)
            for index, (got, want) in enumerate(zip(grad, grad_ref)):
                report(f'mixer_gradient:{dtype}:{d}:{transformed}:{index}', got, want, atol, rtol)

def tensors(state):
    if torch.is_tensor(state):
        return [state]
    if isinstance(state, (tuple, list)):
        return sum((tensors(v) for v in state), [])
    return []

def storage(state):
    ts = tensors(state)
    storages = {(str(t.device), t.untyped_storage().data_ptr()): t.untyped_storage().nbytes() for t in ts}
    return dict(logical_bytes=sum(t.numel() * t.element_size() for t in ts), retained_bytes=sum(storages.values()))

def clone_state(state):
    if torch.is_tensor(state):
        return state.detach().clone()
    if isinstance(state, tuple):
        return tuple(clone_state(v) for v in state)
    if isinstance(state, list):
        return [clone_state(v) for v in state]
    return state

sizes = []
for mode in exp.MODES:
    torch.manual_seed(17)
    model = exp.build(mode, 17).double()
    x = torch.randint(0, 256, (2, 71))
    with torch.no_grad():
        model.eval()
        full, st = model(x, carry=True)
        prefix, _ = model(x[:, :33], carry=True)
        changed = x.clone()
        changed[:, 33:] = torch.randint(0, 256, changed[:, 33:].shape)
        report(f'causal_prefix:{mode}', full[:, :33], prefix)
        report(f'causal_future_perturbation:{mode}', full[:, :33], model(changed)[:, :33])
        state = None
        chunks = []
        for start, end in ((0, 7), (7, 32), (32, 64), (64, 71)):
            y, state = model(x[:, start:end], state, carry=True)
            chunks.append(y)
        report(f'chunk_logits:{mode}', torch.cat(chunks, 1), full)
        for j, (got, want) in enumerate(zip(tensors(state), tensors(st))):
            report(f'chunk_state:{mode}:{j}', got, want)
        state = None
        steps = []
        for j in range(71):
            y, state = model(x[:, j:j + 1], state, carry=True)
            steps.append(y)
        report(f'token_logits:{mode}', torch.cat(steps, 1), full)
        for j, (got, want) in enumerate(zip(tensors(state), tensors(st))):
            report(f'token_state:{mode}:{j}', got, want)
        model.train()
        training_forward = model(x)
        report(f'train_eval_forward:{mode}', training_forward, full)
        model.eval()
        compact = clone_state(st)
        next_tokens = torch.randint(0, 256, (2, 5))
        continued, _ = model(next_tokens, st, carry=True)
        compact_continued, _ = model(next_tokens, compact, carry=True)
        report(f'compact_state_continuation:{mode}', compact_continued, continued, 0, 0)
        sizes.append(dict(mode=mode, params=exp.count(model), mixer_params=sum(exp.count(l.ff) for l in model.core.blocks), state=storage(st), compact_state=storage(compact)))

initialization = {}
for mode in exp.MODES:
    torch.manual_seed(17)
    initialization[mode] = exp.build(mode, 17)
native_state = initialization['native'].state_dict()
for mode in ('walsh', 'band', 'dense_small'):
    m = initialization[mode]
    for name, value in m.state_dict().items():
        if name.startswith('core.blocks.') and '.ff.' in name:
            continue
        report(f'nonmixer_initialization:{mode}:{name}', value, native_state[name], 0, 0)
for name, value in initialization['walsh'].state_dict().items():
    report(f'walsh_band_initialization:{name}', value, initialization['band'].state_dict()[name], 0, 0)

init_stats = {}
z = torch.randn(256, 128)
with torch.no_grad():
    for mode, model in initialization.items():
        ff = model.core.blocks[0].ff
        init_stats[mode] = dict(output_rms=float(ff(z).square().mean().sqrt()), parameters=[dict(name=n, std=float(p.std()), mean=float(p.mean())) for n, p in ff.named_parameters()])

result = dict(scope='engineering only; untrained random fixtures', torch=torch.__version__, passed=sum(r['passed'] for r in records), total=len(records), failures=[r for r in records if not r['passed']], sizes=sizes, initialization=init_stats, checks=records)
out = Path(__file__).parent / 'evidence/audit_original_results.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2))
print(json.dumps({k: v for k, v in result.items() if k != 'checks'}, indent=2))
assert not result['failures'], 'independent checks failed; see results'
