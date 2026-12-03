"""Verify the semantic-scope adapter against its independent contract and prior readout."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY/"permutation"))
from candidate_order import collect_histories, load_model, ORDERS
from models import state_bytes
from model import SemanticScopeCOG, CANDIDATES, ACTION, validate_action_candidates

def same_state(first,second):
    if isinstance(first,torch.Tensor):
        return torch.equal(first,second)
    return len(first)==len(second) and all(same_state(x,y) for x,y in zip(first,second))

def bitwise_forward(native,adapted,histories):
    recorded=[]
    prior=json.loads((STUDY/"READOUT_RESULTS.json").read_text())["cog_original"]["rows"]
    prior_by_seed={row["seed"]:row for row in prior}
    with torch.inference_mode():
        for seed, goal, prefix, variants, original in histories:
            x=torch.from_numpy(prefix[None])
            original_prefix, old_state=native(x)
            changed_prefix, current_state=adapted(x)
            original_steps=int(x[...,ACTION].sum())
            if original_steps==0:
                assert same_state(old_state,current_state)
                assert all(torch.equal(val,changed_prefix[key]) for key,val in original_prefix.items())
            obs=torch.from_numpy(variants)
            validate_action_candidates(obs)
            # Isolate readout using old incoming state as in the previous canonical analysis.
            old_condition,_=adapted(obs[:1].unsqueeze(1), old_state)
            selected_old=int(old_condition["payload"][0,0].argmax())
            assert selected_old==prior_by_seed[seed]["canonical_choice"]
            ref,ref_state=adapted(obs[:1].unsqueeze(1), current_state)
            # ORDERS[0] is ascending, so these four entries are semantic scores.
            scores=ref["payload"][0,0]
            chosen=int(scores.argmax())
            for i,order in enumerate(ORDERS):
                actual,actual_state=adapted(obs[i:i+1].unsqueeze(1),current_state)
                assert torch.equal(actual["payload"][0,0],scores[list(order)])
                assert same_state(actual_state,ref_state)
                assert all(torch.equal(actual[key],ref[key]) for key in ref if key!="payload")
            recorded.append(dict(seed=seed,target=goal,earlier_action_steps=original_steps,
                                 semantic_argmax=chosen,old_prefix_argmax=selected_old,
                                 semantic_logits=scores.tolist(),
                                 carried_bytes=state_bytes(ref_state),native_bytes=state_bytes(old_state)))
    assert all(r["carried_bytes"]==r["native_bytes"] for r in recorded)
    return recorded

def gradients(native,histories):
    # Vary both goal and ordering. Original index-based CE after gathering must
    # backpropagate the same signal as semantic CE on the canonical-input native model.
    adapted=SemanticScopeCOG(copy.deepcopy(native)).double().train()
    reference=copy.deepcopy(native).double().train()
    variant_index=[1,8,17,23]
    samples=[next(h for h in histories if h[1]==goal) for goal in range(4)]
    x=torch.stack([torch.tensor(h[3][i]) for h,i in zip(samples,variant_index)]).double().unsqueeze(1)
    canonical=x.clone()
    canonical[...,CANDIDATES]=adapted.canonical_candidates
    offered_label=torch.tensor([ORDERS[i].index(g) for g,i in enumerate(variant_index)])
    semantic_label=torch.arange(4)
    a=adapted(x)[0]["payload"][:,0]
    b=reference(canonical)[0]["payload"][:,0]
    lossa=F.cross_entropy(a,offered_label)
    lossb=F.cross_entropy(b,semantic_label)
    lossa.backward()
    lossb.backward()
    largest=0.
    paired=0
    for (an,ap),(bn,bp) in zip(adapted.native.named_parameters(),reference.named_parameters(),strict=True):
        assert an==bn and (ap.grad is None)==(bp.grad is None)
        if ap.grad is not None:
            error=float((ap.grad-bp.grad).abs().max())
            largest=max(largest,error)
            paired+=1
            assert torch.allclose(ap.grad,bp.grad,atol=1e-11,rtol=1e-9)
    assert abs(float(lossa.detach()-lossb.detach()))<1e-12
    return dict(trainable_tensors_with_comparable_grad=paired, max_abs_grad_error=largest,
                absolute_ce_difference=abs(float(lossa.detach()-lossb.detach())),optimizer_updates=0)

def verify_nonaction(native,adapted,history):
    prefix=torch.tensor(history[2])
    x=prefix[prefix[:,ACTION]==0].unsqueeze(0)
    validate_action_candidates(x)
    for training in [False,True]:
        native.train(training)
        adapted.train(training)
        expected,state=native(x)
        actual,updated=adapted(x)
        assert same_state(state,updated)
        for k in expected:
            assert torch.equal(expected[k],actual[k])
    native.eval()
    adapted.eval()
    invalid=torch.from_numpy(history[3][:1,None]).clone()
    invalid[...,CANDIDATES]=0
    try:
        validate_action_candidates(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError('malformed duplicate action candidates were accepted')

def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    histories=collect_histories()
    native,_=load_model("cog_original")
    adapted=SemanticScopeCOG(native).eval()
    rows=bitwise_forward(native,adapted,histories)
    verify_nonaction(native,adapted,histories[0])
    gradient_test=gradients(native,histories)
    result=dict(rows=rows,bitwise_cases=len(rows)*24,permutations_per_history=24,
                original_prefix_canonical_correct=sum(r["old_prefix_argmax"]==r["target"] for r in rows),
                full_adapter_prefix_correct=sum(r["semantic_argmax"]==r["target"] for r in rows),
                histories_with_earlier_actions=sum(r["earlier_action_steps"]>0 for r in rows),
                changed_selected_semantic_after_adapting_prefix=sum(r["old_prefix_argmax"]!=r["semantic_argmax"] for r in rows),
                checkpoint="28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273",
                source_sha256=hashlib.sha256((HERE/"model.py").read_bytes()).hexdigest(),
                gradients=gradient_test, native_parameters=sum(p.numel() for p in native.parameters()),
                adapter_parameters=sum(p.numel() for p in adapted.parameters()),
                carried_state_bytes=rows[0]["carried_bytes"],extra_per_stream_state_bytes=0,
                parameter_storage_shared=all(a.data_ptr()==b.data_ptr() for a,b in zip(
                    adapted.parameters(),native.parameters(),strict=True)),
                static_constant_bytes=adapted.canonical_candidates.numel()*adapted.canonical_candidates.element_size(),
                torch=torch.__version__,input_shape="[batch,time,123]")
    (HERE/"CHECKS.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))

if __name__=="__main__":
    main()
