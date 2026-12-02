"""Checkpoint-backed correctness checks. Synthetic IDs; no language-quality claim."""
import argparse, copy, io, json
from pathlib import Path
import torch
from checkpoint_adapter import load_reference, convert_ffns, hidden, leaves, state_bytes, DEFAULT_CHECKPOINT

def maxdiff(a, b):
    return max(float((x-y).abs().max()) for x,y in zip(leaves(a), leaves(b)))

def main(checkpoint):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(40040)
    base, receipt = load_reference(checkpoint)
    models = {'original': base.eval()}
    for label, mode, k in [('grouped_dense','dense',2), ('all_groups','all_groups',2),
                           ('sparse2','routed',2), ('sparse5','routed',5)]:
        models[label] = convert_ffns(copy.deepcopy(base), mode, k).eval()
    x = torch.randint(0, 50257, (1, 137), generator=torch.Generator().manual_seed(9040))
    rows = {}
    with torch.inference_mode():
        original, original_state = base(x, carry=True)
        for label, model in models.items():
            full, full_state = model(x, carry=True)
            chunks, state, start = [], None, 0
            for length in [1, 3, 28, 32, 1, 64, 8]:
                logits, state = model(x[:, start:start+length], state=state, carry=True)
                chunks.append(logits); start += length
                # Real tensor serialization/restoration at every boundary.
                buffer = io.BytesIO(); torch.save(state, buffer); buffer.seek(0)
                state = torch.load(buffer, weights_only=True)
            stream = torch.cat(chunks, 1)
            stream_err = float((full-stream).abs().max())
            state_err = maxdiff(full_state, state)
            altered = x.clone(); altered[:,65:] = (altered[:,65:]+731) % 50257
            causal_err = float((model(altered)[:,:65]-full[:,:65]).abs().max())
            assert stream_err < 3e-4, (label, 'stream', stream_err)
            assert state_err < 5e-5, (label, 'state', state_err)
            # Routing changes GEMM batch sizes when the suffix changes, allowing
            # small roundoff despite token-local FFNs. Independently check fp64 below.
            assert causal_err < 3e-5, (label, 'causal', causal_err)
            dense_err = float((full-original).abs().max())
            if label in ('original','grouped_dense','all_groups'):
                assert dense_err < 3e-4, (label, 'dense', dense_err)
            rows[label] = dict(parameters=sum(p.numel() for p in model.parameters()),
                max_logit_difference_from_original=dense_err,
                max_stream_restore_logit_error=stream_err, max_stream_state_error=state_err,
                causal_prefix_error=causal_err, state=state_bytes(full_state))
            if label.startswith('sparse'):
                # Capture actual layer inputs and selected group frequencies.
                routes = []
                handles = []
                for block in model.core.blocks:
                    def collect(module, args, output):
                        detail = module.route_details(args[0]); idx = detail['indices']
                        routes.append(torch.bincount(idx.reshape(-1), minlength=10).tolist())
                    handles.append(block.ff.register_forward_hook(collect))
                model(x)
                for handle in handles: handle.remove()
                rows[label]['selected_group_counts_137_tokens'] = routes
                precise=copy.deepcopy(model).double()
                causal64=float((precise(x)[:,:65]-precise(altered)[:,:65]).abs().max())
                rows[label]['causal_prefix_error_float64']=causal64
                assert causal64 < 1e-11, (label,'causal64',causal64)
    # Full backbone autograd and FFN conversion gradients using the actual weights.
    # Fixed hidden objective exercises every output coordinate; no parameter updates.
    xx = x[:,:17]
    upstream = torch.randn(1,17,64, generator=torch.Generator().manual_seed(882))
    gradients = {}
    for label, model in models.items():
        model.train(); model.zero_grad(set_to_none=True)
        hh, _ = hidden(model, xx)
        (hh*upstream).sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        grads = {name:p.grad.detach().clone() for name,p in model.named_parameters() if p.grad is not None}
        if label != 'original':
            for i, block in enumerate(model.core.blocks):
                prefix = f'core.blocks.{i}.ff.'
                grads[prefix+'0.weight'] = block.ff.w1.grad.reshape(1690,64)
                grads[prefix+'0.bias'] = block.ff.b1.grad.reshape(1690)
                grads[prefix+'2.weight'] = block.ff.w2.grad.permute(1,0,2).reshape(64,1690)
                grads[prefix+'2.bias'] = block.ff.b2.grad
        if label in ('grouped_dense','all_groups'):
            errors = {n:float((gradients[n]-grads[n]).abs().max()) for n in gradients}
            rows[label]['max_backbone_gradient_absolute_error'] = max(errors.values())
            for n in gradients:
                torch.testing.assert_close(grads[n], gradients[n], rtol=1e-3, atol=5e-4, msg=n)
        if label == 'original': gradients = grads
        if label.startswith('sparse'):
            rows[label]['router_weight_gradient_norms'] = [float(b.ff.router.weight.grad.norm()) for b in model.core.blocks]
            assert all(v > 0 for v in rows[label]['router_weight_gradient_norms'])
    report = dict(engineering_only=True, scientific_fits=0, optimizer_updates=0,
        torch=str(torch.__version__), fixture='137 deterministic synthetic vocabulary IDs; not TinyStories evaluation',
        checkpoint=receipt, modes=rows, passed=True)
    dest=Path(__file__).with_name('checkpoint_validation.json')
    dest.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',type=Path,default=DEFAULT_CHECKPOINT)
    main(parser.parse_args().checkpoint)
