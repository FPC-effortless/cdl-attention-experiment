"""Fixed zero-update conversion diagnosis on the original development panel."""
import argparse, copy, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from variants import HERE, load_reference, convert, hidden, DEFAULT_CHECKPOINT

def main(checkpoint):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    plan_path=HERE/'evaluation_plan.json';plan=json.loads(plan_path.read_text())
    data_path=HERE/'data/dev.npy'
    assert hashlib.sha256(data_path.read_bytes()).hexdigest()==plan['development_sha256']
    data=np.load(data_path,allow_pickle=False)
    assert data.shape==(192,129) and data.dtype==np.uint16
    tokens=torch.from_numpy(data.astype(np.int64))
    base,receipt=load_reference(checkpoint);base.eval()
    results={};baseline_predictions=None
    for arm in plan['arms']:
        if arm=='original_dense':model=base
        else:
            kind,k=arm.rsplit('_k',1)
            model=convert(copy.deepcopy(base),k=int(k),routing=kind).eval()
        counts=[torch.zeros(10,dtype=torch.int64) for _ in range(2)]
        norms=[0.,0.];rows=[0,0];hooks=[]
        def hook(i):
            def collect(module,args,out):
                norms[i]+=float(out.square().sum());rows[i]+=out.numel()//64
                if hasattr(module,'route_details'):
                    index=module.route_details(args[0])['indices']
                    counts[i].add_(torch.bincount(index.flatten(),minlength=10))
            return collect
        for i,block in enumerate(model.core.blocks):hooks.append(block.ff.register_forward_hook(hook(i)))
        losses=[];predictions=[];start=time.perf_counter()
        with torch.inference_mode():
            for window in tokens:
                h,_=hidden(model,window[None,:-1])
                logits=F.linear(h[0],model.core.emb.weight)
                loss=F.cross_entropy(logits,window[1:],reduction='none')
                assert torch.isfinite(loss).all(),arm
                losses.append(float(loss.double().mean()))
                predictions.append(logits.argmax(-1))
        for h in hooks:h.remove()
        pred=torch.stack(predictions)
        if arm=='original_dense':baseline_predictions=pred
        mean=float(np.mean(losses))
        results[arm]=dict(mean_nats_per_target=mean,perplexity=math.exp(mean),
            per_window_nats=losses,prediction_agreement_with_original=float((pred==baseline_predictions).double().mean()),
            selected_group_counts=[c.tolist() for c in counts] if arm!='original_dense' else None,
            mean_squared_ffn_output_norm=[n/r for n,r in zip(norms,rows)],
            evaluation_seconds_with_diagnostics=time.perf_counter()-start)
        print(arm,mean,results[arm]['prediction_agreement_with_original'],flush=True)
        if model is not base:del model
    assert abs(results['original_dense']['mean_nats_per_target']-2.5016981549561024)<2e-5
    for row in results.values():row['delta_nats_from_original']=row['mean_nats_per_target']-results['original_dense']['mean_nats_per_target']
    report=dict(checkpoint=receipt,development_sha256=plan['development_sha256'],
        evaluation_plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        windows=192,prediction_targets=24576,torch=str(torch.__version__),dtype='float32',device='cpu',
        optimizer_updates=0,training_targets=0,existing_development_panel=True,fresh_confirmation=False,
        mean_type='token-weighted; windows have equal length',results=results,
        limitations=['No router or group weight was trained.','This is development diagnosis, not generalization confirmation.',
                    'Diagnostic hook overhead means elapsed evaluation time is not a serving benchmark.'])
    (HERE/'development_results.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,default=DEFAULT_CHECKPOINT)
    main(p.parse_args().checkpoint)
