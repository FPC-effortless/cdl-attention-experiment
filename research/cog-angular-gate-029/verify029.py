"""Independently reload finalist checkpoints and replay four sealed worlds."""
from transfer029 import winner_model, sealed, ROOT, SEEDS, make_rows, evaluate, s, torch, json, np
if __name__=='__main__':
    torch.set_num_threads(1)
    tag=json.loads((ROOT/'all-choice.json').read_text())['best']
    worlds,pairs=sealed();checks={}
    with torch.inference_mode():
        for seed in SEEDS:
            model=winner_model(seed,tag);sample=make_rows(*worlds[0],pairs['7-first'][0],0,'match','far')[0][0]
            x=s.old.ids([sample]);full=model(x)
            errors=[]
            for cut in (8,11,54):
                _,carry=model(x[:,:cut],carry=True)
                errors.append((model(x[:,cut:],state=carry)-full[:,cut:]).abs().max().item())
            pred=evaluate(model,'match','far',worlds[:4],pairs['7-first'][:4],True)
            reference=json.loads((ROOT/f'transfer-{seed}.json').read_text())[f'{tag}-{tag}-7-first-far'][:4]
            assert np.array_equal(pred,reference)
            assert max(errors)<.002
            checks[seed]=dict(max_logit_error=max(errors),replayed_answers=64)
    (ROOT/'verification.json').write_text(json.dumps(checks,indent=2))
