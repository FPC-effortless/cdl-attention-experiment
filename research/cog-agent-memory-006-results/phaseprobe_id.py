"""Fresh in-distribution teacher probe and phase-conditioned index diagnostics."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phaseprobe import probe,sha,STUDY,REMOTE
from evaluate import load_qualified
from train import make_batch,digest_json
from observations import PHASES,FEATURE_LAYOUT


@torch.inference_mode()
def index_probe(model,specs):
    matrices={phase:np.zeros((4,4),np.int64) for phase in PHASES}
    offsets={};offset=0
    for name,width in FEATURE_LAYOUT:offsets[name]=offset;offset+=width
    values={phase:np.zeros((4,4),np.int64) for phase in PHASES}
    for begin in range(0,len(specs),16):
        x,labels,valid,_,_=make_batch(specs[begin:begin+16],torch.device('cpu'))
        state=None
        for offset in range(0,x.shape[1],128):
            xb=x[:,offset:offset+128];target=labels['payload'][:,offset:offset+128]
            logits,state=model(xb,state);pred=logits['payload'].argmax(-1)
            phases=xb[...,:4].argmax(-1)
            for pi,phase in enumerate(PHASES):
                chosen=(target!=-100)&(phases==pi)
                flat=(target[chosen]*4+pred[chosen]).numpy()
                matrices[phase]+=np.bincount(flat,minlength=16).reshape(4,4)
            chosen=(target!=-100)&(phases==PHASES.index('action'))
            start=offsets['payload_candidates']
            payload=(xb[...,start:start+16].reshape(*xb.shape[:2],4,4)[...,0]*16).round().long()
            truth=payload.gather(-1,target.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            guessed=payload.gather(-1,pred.unsqueeze(-1)).squeeze(-1)
            flat=(truth[chosen]*4+guessed[chosen]).numpy()
            values['action']+=np.bincount(flat,minlength=16).reshape(4,4)
    return dict(by_phase={phase:dict(positive_labels=int(matrix.sum()),
                    true_candidate_indices=matrix.sum(1).tolist(),predicted_candidate_indices=matrix.sum(0).tolist(),
                    candidate_index_confusion=matrix.tolist(),
                    dominant_predicted_index=int(matrix.sum(0).argmax()) if matrix.sum() else None,
                    dominant_index_fraction=float(matrix.sum(0).max()/matrix.sum()) if matrix.sum() else None)
                for phase,matrix in matrices.items()},
                action_decoded_value_confusion=values['action'].tolist(),
                action_true_values=values['action'].sum(1).tolist(),
                action_predicted_values=values['action'].sum(0).tolist())


def main():
    torch.set_num_threads(2);start=time.monotonic()
    plan=json.loads((HERE/'ID_PHASE_PROBE_PANEL.json').read_text())
    assert digest_json(plan['specs'])==plan['panel_sha256']
    prior=json.loads((HERE/'PHASE_PROBE.json').read_text())
    fresh=prior['fresh_specs'];old_digest=sha(HERE/'PHASE_PROBE.json')
    result=dict(inference_only=True,optimizer_updates=0,device='CPU',torch=torch.__version__,
                source_sha256=sha(__file__),plan=plan,prior_phase_probe_sha256=old_digest,
                source_observation='Frozen006 weights and observation semantics unchanged',arms={})
    for arm in ('cog','gru','mlp'):
        checkpoint=REMOTE/f'fits/{arm}/complete.pt'
        assert sha(checkpoint)==prior['arms'][arm]['checkpoint_sha256']
        model,ck=load_qualified(checkpoint,torch.device('cpu'))
        id_result=probe(model,plan['specs'])
        id_indices=index_probe(model,plan['specs'])
        fresh_indices=index_probe(model,fresh)
        result['arms'][arm]=dict(checkpoint_sha256=sha(checkpoint),
                                in_distribution_teacher=id_result,
                                in_distribution_payload_indices=id_indices,
                                existing_fresh_heldout_payload_indices=fresh_indices)
        (HERE/'ID_PHASE_PROBE.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(dict(arm=arm,id_copy=id_result['by_phase']['update']['payload'],
            id_scope=id_result['by_phase']['action']['payload'],id_action_recall=id_result['action_class_recall'],
            id_scope_indices=id_indices['by_phase']['action'],
            heldout_scope_indices=fresh_indices['by_phase']['action'])),flush=True)
    assert sha(HERE/'PHASE_PROBE.json')==old_digest
    result['complete']=True;result['seconds']=time.monotonic()-start
    (HERE/'ID_PHASE_PROBE.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
