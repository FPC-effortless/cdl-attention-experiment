"""Post-fit teacher-phase diagnostics on frozen trained weights; no fitting."""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent/'cog_agent_memory_006'
REMOTE = STUDY/'remote_output/cog-agent-memory-006'
sys.path.insert(0,str(STUDY))
from evaluate import load_qualified
from train import make_batch,digest_json
from observations import HEAD_SIZES,PHASES,ACTIONS,FEATURE_LAYOUT


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.inference_mode()
def probe(model,specs):
    total={k:dict(count=0,correct=0) for k in HEAD_SIZES}
    by_phase={phase:{k:dict(count=0,correct=0) for k in HEAD_SIZES} for phase in PHASES}
    matrices={k:np.zeros((n,n),np.int64) for k,n in HEAD_SIZES.items()}
    payload_by_action={name:dict(count=0,correct=0) for name in ACTIONS}
    scope_values=np.zeros((4,4),np.int64)
    action_payload_copies_packet=0
    feature_offsets={};offset=0
    for name,width in FEATURE_LAYOUT:
        feature_offsets[name]=offset;offset+=width
    event_count=0
    for begin in range(0,len(specs),16):
        x,targets,valid,_,_=make_batch(specs[begin:begin+16],torch.device('cpu'))
        state=None;event_count+=int(valid.sum())
        for offset in range(0,x.shape[1],128):
            xb=x[:,offset:offset+128]
            labels={k:v[:,offset:offset+128] for k,v in targets.items()}
            logits,state=model(xb,state)
            predicted={k:v.argmax(-1) for k,v in logits.items()}
            phases=xb[...,:4].argmax(-1)
            for name,n in HEAD_SIZES.items():
                target=labels[name];pred=predicted[name];active=target!=-100
                right=(target==pred)&active
                total[name]['count']+=int(active.sum());total[name]['correct']+=int(right.sum())
                flat=(target[active]*n+pred[active]).numpy()
                matrices[name]+=np.bincount(flat,minlength=n*n).reshape(n,n)
                for pi,phase in enumerate(PHASES):
                    chosen=active&(phases==pi)
                    by_phase[phase][name]['count']+=int(chosen.sum())
                    by_phase[phase][name]['correct']+=int((right&chosen).sum())
            for index,action in enumerate(ACTIONS):
                chosen=(labels['action']==index)&(labels['payload']!=-100)
                payload_by_action[action]['count']+=int(chosen.sum())
                payload_by_action[action]['correct']+=int(((labels['payload']==predicted['payload'])&chosen).sum())
            chosen=(phases==PHASES.index('action'))&(labels['payload']!=-100)
            start=feature_offsets['payload_candidates']
            values=(xb[...,start:start+16].reshape(*xb.shape[:2],4,4)[...,0]*16).round().long()
            true_value=values.gather(-1,labels['payload'].clamp_min(0).unsqueeze(-1)).squeeze(-1)
            pred_value=values.gather(-1,predicted['payload'].unsqueeze(-1)).squeeze(-1)
            encoded=(true_value[chosen]*4+pred_value[chosen]).numpy()
            scope_values+=np.bincount(encoded,minlength=16).reshape(4,4)
            packet_value=(xb[...,feature_offsets['packet_payload']]*16).round().long()
            action_payload_copies_packet+=int(((pred_value==packet_value)&chosen).sum())
    def accuracies(mapping):
        for v in mapping.values():v['accuracy']=v['correct']/v['count'] if v['count'] else None
    accuracies(total)
    for phase in PHASES:accuracies(by_phase[phase])
    accuracies(payload_by_action)
    recall={name:dict(count=int(matrices['action'][i].sum()),correct=int(matrices['action'][i,i]),
                     recall=float(matrices['action'][i,i]/matrices['action'][i].sum())
                     if matrices['action'][i].sum() else None) for i,name in enumerate(ACTIONS)}
    return dict(episodes=len(specs),events=event_count,head_totals=total,by_phase=by_phase,
                payload_by_true_action=payload_by_action,action_class_recall=recall,
                remembered_scope_value_confusion=scope_values.tolist(),
                remembered_scope_true_value_counts=scope_values.sum(1).tolist(),
                remembered_scope_predicted_value_counts=scope_values.sum(0).tolist(),
                scoped_actions_where_predicted_payload_equals_current_packet_payload=action_payload_copies_packet,
                confusion_matrices={k:v.tolist() for k,v in matrices.items()},
                confusion_orientation='rows true class, columns predicted class',
                action_classes=list(ACTIONS),panel_sha256=digest_json(specs))


def main():
    torch.set_num_threads(2)
    start=time.monotonic()
    panel=json.loads((HERE/'DIAGNOSTIC_PANEL.json').read_text())
    fresh=[s for s in panel['specs'] if s['delay']==0]
    assert len(fresh)==32
    original=json.loads((REMOTE/'evaluation/evaluation_results.json').read_text())
    old=[s for s in original['manifest']['specs'] if s['delay']==0]
    assert len(old)==16
    output_index=json.loads((REMOTE/'OUTPUT_SHA256.json').read_text())
    result=dict(purpose='post-fit attribution, not closed-loop capability',
                inference_only=True,optimizer_updates=0,scientific_fits=0,
                device='CPU',torch=torch.__version__,numpy=np.__version__,
                source_sha256=sha(__file__),diagnostic_panel_file_sha256=sha(HERE/'DIAGNOSTIC_PANEL.json'),
                fresh_specs=fresh,original_panel_recheck_specs=old,arms={},
                limitations=['Teacher memory operations produce the observations; this is conditional local accuracy, not own-choice success.',
                    'CPU replay checks categorical behavior; it is not a GPU timing or cross-device bitwise-equivalence claim.'])
    for arm in ('cog','gru','mlp'):
        ckpath=REMOTE/f'fits/{arm}/complete.pt'
        digest=sha(ckpath)
        assert digest==output_index[f'fits/{arm}/complete.pt']
        model,ck=load_qualified(ckpath,torch.device('cpu'))
        fresh_result=probe(model,fresh)
        old_result=probe(model,old)
        gpu=original['arms'][arm]['teacher_forced']
        parity={head:dict(cpu_count=old_result['head_totals'][head]['count'],
                          gpu_count=gpu['labels'][head],
                          cpu_correct=old_result['head_totals'][head]['correct'],
                          gpu_correct=gpu['correct'][head],
                          counts_equal=old_result['head_totals'][head]['count']==gpu['labels'][head],
                          correct_equal=old_result['head_totals'][head]['correct']==gpu['correct'][head])
                for head in HEAD_SIZES}
        result['arms'][arm]=dict(checkpoint_sha256=digest,fit_identity_sha256=ck['identity_sha256'],
            trained_events=ck['counters']['events'],fresh_teacher_phase_probe=fresh_result,
            original_short_teacher_cpu_recheck=old_result,
            original_gpu_teacher_recheck=parity,
            all_gpu_cpu_teacher_counts_match=all(v['counts_equal'] and v['correct_equal'] for v in parity.values()))
        (HERE/'PHASE_PROBE.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(dict(arm=arm,copy_payload=fresh_result['by_phase']['update']['payload'],
            remembered_scope_payload=fresh_result['by_phase']['action']['payload'],
            action_class_recall=fresh_result['action_class_recall'],
            gpu_cpu_teacher_counts_match=result['arms'][arm]['all_gpu_cpu_teacher_counts_match'])),flush=True)
        del model
    result['complete']=True;result['seconds']=time.monotonic()-start
    (HERE/'PHASE_PROBE.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
