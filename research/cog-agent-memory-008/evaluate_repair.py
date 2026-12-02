"""Prepared prospective evaluator; importing does not inspect future episodes."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch

from baseline import training,models,evaluation,observations
from train_repair import RepairConfig,identity_for,validate_recipe

ROOT=Path(__file__).resolve().parent

def qualify(checkpoints):
    if set(checkpoints)!=set(('cog_original','gru_original','cog_balanced','gru_balanced')):
        raise ValueError('Both completed original and balanced arms are required')
    first=None
    for name,ck in checkpoints.items():
        if not ck['complete'] or ck['counters']['events']!=2097152:
            raise ValueError('All fits must complete exactly the common exposure before evaluation')
        config=dict(ck['identity']['config'])
        validate_recipe(RepairConfig(**config) if 'loss_regime' in config
                        else training.TrainConfig(**config))
        arm,regime=name.split('_')
        if config['arm']!=arm or config.get('loss_regime','original')!=('balanced_payload' if regime=='balanced' else 'original'):
            raise ValueError('Incorrect checkpoint/loss label')
        expected=(identity_for(RepairConfig(**config)) if 'loss_regime' in config
                  else training.identity_for(training.TrainConfig(**config)))
        if ck['identity_sha256']!=training.digest_json(expected):
            raise ValueError('Checkpoint source/config identity mismatch')
        for key in ('arm','loss_regime','final_panel_seed','final_delays','final_sessions_per_delay'):
            config.pop(key,None)
        comparison=(config,training.digest_json(ck['counters']['corpus_batch_digests']),
            {key:ck['runtime'][key] for key in ('torch','numpy','cuda','cudnn','device_name')})
        if first is None:first=comparison
        elif comparison!=first:
            raise ValueError('Control reuse requires identical recipe, corpus, exposure and runtime; rerun original control otherwise')
    for arm in ('cog','gru'):
        original=checkpoints[arm+'_original'];balanced=checkpoints[arm+'_balanced']
        if original['architecture']!=balanced['architecture']:
            raise ValueError('Architecture changed')
        original_sources=original['identity']['source_hashes']
        balanced_sources=balanced['identity']['source_hashes']
        if original['identity']['protocol']=='cog-agent-memory-008-loss-only-v1':
            if original_sources!=balanced_sources:
                raise ValueError('Fresh008 original and balanced fits require identical source wrappers')
        else:
            for key,value in original_sources.items():
                if balanced_sources.get('006/'+key)!=value:
                    raise ValueError('Balanced fit did not use the same unchanged006 implementation')

@torch.inference_mode()
def phase_accuracy(model,specs,device):
    from losses import phase_masks
    x,targets,_,_,_=training.make_batch(specs,device)
    counts={name:0 for name in ('update_copy','action_scope')}
    correct=dict(counts);state=None
    for start in range(0,x.shape[1],128):
        features=x[:,start:start+128]
        logits,state=model(features,state)
        target=targets['payload'][:,start:start+128]
        for name,mask in phase_masks(features).items():
            mask=mask & (target!=-100)
            counts[name]+=int(mask.sum())
            correct[name]+=int(((logits['payload'].argmax(-1)==target)&mask).sum())
    return {name:dict(labels=counts[name],correct=correct[name],
                     accuracy=correct[name]/max(1,counts[name])) for name in counts}

def run(paths,output,device='cuda:0',max_seconds=9000.):
    if torch.device(device).type!='cuda':raise RuntimeError('Future scientific evaluation requires CUDA')
    checkpoints={name:torch.load(path,map_location='cpu',weights_only=False) for name,path in paths.items()}
    qualify(checkpoints)
    panel=json.loads((ROOT/'future_panel.json').read_text())
    specs=panel['specs'];output=Path(output);output.mkdir(parents=True,exist_ok=True)
    deadline=time.monotonic()+max_seconds
    result=dict(panel=panel,complete=True,arms={},no_tuning_on_this_panel=True)
    for name,ck in checkpoints.items():
        config=ck['identity']['config']
        model=models.build_model(config['arm'],observations.FEATURE_DIM,observations.HEAD_SIZES,
            config['seed'],config['ff_width']).to(device).eval()
        model.load_state_dict(ck['model'],strict=True)
        cells=[]
        for delay in panel['delays']:
            cell=evaluation.closed_loop(model,[s for s in specs if s['delay']==delay],
                torch.device(device),16,'none',deadline)
            cell['delay']=delay;cells.append(cell)
            (output/f'{name}_delay{delay}.json').write_text(json.dumps(cell,indent=2)+'\n')
            if not cell['complete']:result['complete']=False;break
        row=dict(closed_loop=evaluation.merge_cells(cells,len(specs)),
            checkpoint_sha256=hashlib.sha256(Path(paths[name]).read_bytes()).hexdigest())
        if result['complete']:
            row['teacher_forced_payload_by_phase']=phase_accuracy(model,
                [s for s in specs if s['delay']==0],device)
        result['arms'][name]=row
        (output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
        del model
        torch.cuda.empty_cache()
        if not result['complete']:break
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('cog_original','gru_original','cog_balanced','gru_balanced'):
        p.add_argument('--'+name.replace('_','-'),type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--max-seconds',type=float,default=9000.)
    args=p.parse_args()
    run({name:getattr(args,name) for name in ('cog_original','gru_original','cog_balanced','gru_balanced')},
        args.output,args.device,args.max_seconds)
