"""Checkpoint-backed continuation/ownership tests for the consolidated reference."""
import io,json
from pathlib import Path
import torch
import run as r
from reference import ContextualCOGReference
from state_accounting import count_state

def main():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    results=[]
    with torch.inference_mode():
        for seed in r.ds.SEEDS:
            m,_,receipt=r.load_terminal(Path('inputs'),'U_ctx',seed)
            x=(torch.arange(2048)%256)[None]
            native,state,_=r.ds.prefix(m,x[:,:768])
            ref=ContextualCOGReference(m,receipt['sha256']);z=ref.feed(x[:,:768])
            assert torch.equal(native,z)
            assert count_state(ref.state)['unique_backing_storage_bytes']==3488
            snapshot=ref.snapshot();buf=io.BytesIO();torch.save(snapshot,buf);buf.seek(0)
            loaded=torch.load(buf,weights_only=True)
            restored_model,_,_=r.load_terminal(Path('inputs'),'U_ctx',seed)
            restored=ContextualCOGReference(restored_model,receipt['sha256']);restored.restore(loaded)
            original_context=restored.state[1].clone()
            loaded['state'][1].add_(1.)
            assert torch.equal(original_context,restored.state[1])
            expected,_,_=r.ds.prefix(m,x[:,768:],state)
            actual=restored.feed(x[:,768:]);error=float((expected-actual).abs().max())
            assert error==0
            bad=dict(snapshot);bad['checkpoint_sha']='0'*64
            try:restored.restore(bad)
            except ValueError:pass
            else:raise AssertionError('Checkpoint mismatch accepted')
            results.append({'seed':seed,'prefix_logit_error':0.,'pause_restore_continuation_logit_error':error,'retained_bytes':count_state(ref.state)['unique_backing_storage_bytes'],'checkpoint_mismatch_rejected':True})
    Path('results/reference_tests.json').write_text(json.dumps({'scope':'Engineering checkpoint compatibility only; separate model instances, same process; no quality claim','rows':results},indent=2))
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
