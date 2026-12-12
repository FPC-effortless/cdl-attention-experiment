"""Natural QA routing attribution: actual selection, attention mass, and rank-prior-preserving oracle.
Oracle intervention uses answer annotations; never reported as learned recall.
"""
import argparse,inspect,json,math,textwrap,types
from pathlib import Path
import torch
from torch.nn import functional as F
from model import Model,Config,GQA
from train import load
from evaluate_natural_recall import panel,sha,tensor,candidate_scores
from audit_recall_coverage import spans

def install(model,start,answer_spans,oracle):
    old=[];rows=[]
    for layer,blk in enumerate(model.blocks):
        if not isinstance(blk,GQA) or blk.mode not in ("assisted","fifo"):continue
        method=blk.recall_attention.__func__
        cursor=[start];pending=[]
        def before(b,ids,prior,bank,raw_scores,cursor=cursor,pending=pending,layer=layer):
            if ids.size(0)!=1:raise ValueError("single example only")
            current=cursor[0]//b.block
            if len(bank)!=min(b.archive,max(0,current-b.recent)):
                raise ValueError("noncontiguous or cleared archive")
            origin=current-b.recent-len(bank)
            if (cursor[0]+ids.size(1)-1)//b.block!=current:
                raise ValueError("recall call crosses block boundary")
            available=set(range(origin,origin+len(bank)))
            blocksets=[set(range(s//b.block,(e-1)//b.block+1)) for s,e in answer_spans]
            complete=[x for x in blocksets if x<=available]
            original=set().union(*blocksets)
            targets=original&available
            local={i for i in original if current-b.recent<=i<=current}
            evicted={i for i in original if i<origin}
            future={i for i in original if i>current}
            if targets|local|evicted|future!=original:raise RuntimeError("unaccounted answer block")
            # Choose most recent fully resident occurrence, never by model score.
            chosen=max(complete,key=lambda x:(max(x),-len(x))) if complete else set()
            ids=ids.clone();prior=prior.clone()
            pending.clear()
            for j in range(ids.size(1)):
                natural=[origin+int(x) for x in ids[0,j]]
                before_prior=prior[0,j].tolist()
                raw=raw_scores[0,j] if raw_scores is not None else None
                weakest=min(float(raw[x-origin]) for x in natural) if raw is not None else None
                raw_targets=[{"block":x,"raw_score":float(raw[x-origin]),"gap_to_weakest_selected":float(raw[x-origin])-weakest,"rank_min":1+int((raw>raw[x-origin]).sum())} for x in sorted(targets)] if raw is not None else None
                if oracle and chosen and len(chosen)<=ids.size(-1) and not any(x<=set(natural) for x in complete):
                    # Preserve exact multiset of original rank priors, reassign best
                    # slots to the oracle evidence blocks, fill with natural IDs.
                    ranks=prior[0,j].argsort(descending=True).tolist()
                    replacement=sorted(chosen)+[x for x in natural if x not in chosen]
                    for rank,block_id in zip(ranks,replacement):
                        ids[0,j,rank]=block_id-origin
                selected=[origin+int(x) for x in ids[0,j]]
                row={"layer":layer,"position":cursor[0]+j,"resident_answer_blocks":sorted(targets),
                     "complete_answer_resident":bool(complete),"natural_selected_blocks":natural,
                     "answer_block_lifecycle":{"archive_resident":sorted(targets),"local":sorted(local),"fifo_evicted":sorted(evicted),"not_yet_written":sorted(future),"degradation_status":"not_measured"},"raw_target_scores":raw_targets,"raw_natural_selected_scores":[float(raw[x-origin]) for x in natural] if raw is not None else None,"natural_priors":[v if math.isfinite(v) else None for v in before_prior],"selected_raw_scores":[float(raw[x-origin]) for x in selected] if raw is not None else None,
                     "selected_blocks":selected,"complete_answer_selected":any(x<=set(selected) for x in complete),
                     "any_answer_selected":bool(targets&set(selected)),
                     "prior_multiset_preserved":before_prior==prior[0,j].tolist()}
                slots=[i for i,x in enumerate(selected) if x in targets]
                # Union exact annotated answer byte positions (do not double count repeats).
                answer_offsets=sorted({i*b.block+offset for i in slots for offset in range(b.block) if any(s<=selected[i]*b.block+offset<e for s,e in answer_spans)})
                pending.append((row,slots,b.block,answer_offsets))
            cursor[0]+=ids.size(1)
            return ids,prior
        def after(wr,pending=pending):
            for j,(row,slots,width,answer_offsets) in enumerate(pending):
                # wr: B, KV heads, groups, time, retrieved blocks * block width.
                mass=wr[0,:,:,j].reshape(wr.size(1),wr.size(2),-1,width).sum(-1)
                row["answer_block_attention_mass"]=float(mass[...,slots].sum(-1).mean()) if slots else 0.
                exact=float(wr[0,:,:,j,answer_offsets].sum(-1).mean()) if answer_offsets else 0.
                block_mass=row["answer_block_attention_mass"]
                row["answer_byte_attention_mass"]=exact
                row["other_bytes_in_answer_blocks_mass"]=max(0.,block_mass-exact)
                row["answer_byte_fraction_of_answer_block_mass"]=exact/block_mass if block_mass>0 else None
                row["selected_answer_byte_count"]=len(answer_offsets)
                rows.append(row)
        src=textwrap.dedent(inspect.getsource(method))
        a="    ix = torch.arange(b,device=q.device)[:,None,None]"
        z="    wl,wr = w.split((local.size(-1),remote.size(-1)),-1)"
        if src.count(a)!=1 or src.count(z)!=1:raise ValueError("unexpected routing implementation")
        ns=dict(method.__globals__)|{"before_trace":before,"after_trace":after}
        exec(src.replace(a,"    ids,prior = before_trace(self,ids,prior,bank,score if self.mode == \"assisted\" else None)\n"+a).replace(z,z+"\n    after_trace(wr)"),ns)
        old.append((blk,blk.recall_attention,cursor));blk.recall_attention=types.MethodType(ns[method.__name__],blk)
    return old,rows

@torch.no_grad()
def traced_scores(model,history,question,candidates,answer_spans,device,oracle):
    _,state=model(tensor(history,device),carry=True)
    prompt=b"\nQuestion: "+question+b"\nAnswer: "
    old,trace=install(model,len(history),answer_spans,oracle)
    try:
        out,state=model(tensor(prompt,device),state,True)
        if not old or any(cursor[0]!=len(history)+len(prompt) for _,_,cursor in old):
            raise ValueError("incomplete prompt routing trace")
    finally:
        for blk,method,_ in old:blk.recall_attention=method
    scores=[]
    for c in candidates:
        target=tensor(c,device)
        more,_=model(target[:,:-1],state,True)
        logits=torch.cat((out[:,-1:],more),1)
        scores.append(float(-F.cross_entropy(logits.flatten(0,1),target.flatten(),reduction="sum")))
    return scores,trace

def margin(scores,index):
    return scores[index]-max(x for i,x in enumerate(scores) if i!=index)

def main():
    p=argparse.ArgumentParser()
    for arg in ("squad","test","train","valid","checkpoint","out"):p.add_argument("--"+arg,required=True)
    p.add_argument("--device",default="cpu");p.add_argument("--examples",type=int,default=32)
    a=p.parse_args();saved=torch.load(a.checkpoint,map_location="cpu",weights_only=True);cfg=saved["config"]
    if sha(a.train)!=cfg["train_sha256"] or sha(a.valid)!=cfg["valid_sha256"]:raise ValueError("checkpoint corpus mismatch")
    here=Path(__file__).resolve().parent
    for rel,expected in cfg["source_sha256"].items():
        if sha(here.parent/rel)!=expected:raise ValueError("checkpoint source mismatch")
    train,valid,test=(load(p,4096) for p in (a.train,a.valid,a.test))
    if train[1]&valid[1] or train[1]&test[1] or valid[1]&test[1]:raise ValueError("split overlap")
    if cfg["model_config"]["mode"] not in ("hybrid_assisted","hybrid_assisted_hard","hybrid_fifo"):raise ValueError("archive model required")
    device=torch.device(a.device);model=Model(Config(**cfg["model_config"])).to(device)
    model.load_state_dict(saved["model"]);model.eval()
    cases=panel(a.squad,load(a.test,8192)[0],a.examples)
    receipt={"scope":"oracle intervention restricted to question prompt; answer-conditioned selection is not learned accuracy","mode":cfg["model_config"]["mode"],"seed":cfg["seed"],"step":saved["step"],"checkpoint_sha256":sha(a.checkpoint),"squad_sha256":sha(a.squad),"test_sha256":sha(a.test),"rows":[]}
    for distance in (768,1024,1536,2048):
        for qid,title,ctx,q,cs,ix,noise in cases:
            history=ctx+noise[len(ctx):len(ctx)+distance]
            occurrence=spans(ctx,cs[ix])
            normal,tr=traced_scores(model,history,q,cs,occurrence,device,False)
            reference=candidate_scores(model,history,q,cs,device)
            torch.testing.assert_close(torch.tensor(normal),torch.tensor(reference),atol=1e-5,rtol=1e-6)
            forced,oracle=traced_scores(model,history,q,cs,occurrence,device,True)
            no_evidence= candidate_scores(model,noise[:len(ctx)]+noise[len(ctx):len(ctx)+distance],q,cs,device)
            final=max(x["position"] for x in tr)
            last=[t for t in tr if t["position"]==final]
            evidence_lift=margin(normal,ix)-margin(no_evidence,ix)
            max_block_mass=max(t["answer_block_attention_mass"] for t in last)
            max_byte_mass=max(t["answer_byte_attention_mass"] for t in last)
            # Exploratory flag, not causal proof of entity collision. Thresholds fixed before rerun.
            flags={"high_block_low_lift":max_block_mass>=.05 and evidence_lift<=.01,"high_block_low_exact_byte_share":any(t["answer_block_attention_mass"]>=.05 and t["answer_byte_fraction_of_answer_block_mass"] is not None and t["answer_byte_fraction_of_answer_block_mass"]<.1 for t in last)}
            row={"id":qid,"distance":distance,"correct_index":ix,"natural_scores":normal,"oracle_scores":forced,"natural_margin":margin(normal,ix),"no_evidence_scores":no_evidence,"evidence_margin_lift_nats":evidence_lift,"max_final_answer_block_mass":max_block_mass,"max_final_answer_byte_mass":max_byte_mass,"diagnostic_flags":flags,"oracle_margin":margin(forced,ix),"natural_trace":tr,"oracle_trace":oracle,"final_query_position":final}
            receipt["rows"].append(row)
        subset=[r for r in receipt["rows"] if r["distance"]==distance]
        final=[t for r in subset for t in r["natural_trace"] if t["position"]==r["final_query_position"] and t["complete_answer_resident"]]
        summary={"distance":distance,"cases":len(subset),"eligible_layer_queries":len(final),"natural_complete_selection":sum(t["complete_answer_selected"] for t in final),"mean_answer_block_mass":sum(t["answer_block_attention_mass"] for t in final)/len(final) if final else None,"natural_accuracy":sum(max(range(4),key=lambda i:r["natural_scores"][i])==r["correct_index"] for r in subset)/len(subset),"oracle_accuracy":sum(max(range(4),key=lambda i:r["oracle_scores"][i])==r["correct_index"] for r in subset)/len(subset),"mean_oracle_margin_lift_nats":sum(r["oracle_margin"]-r["natural_margin"] for r in subset)/len(subset)}
        summary["high_block_low_lift_count"]=sum(r["diagnostic_flags"]["high_block_low_lift"] for r in subset)
        summary["high_block_low_exact_byte_share_count"]=sum(r["diagnostic_flags"]["high_block_low_exact_byte_share"] for r in subset)
        summary["mean_evidence_margin_lift_nats"]=sum(r["evidence_margin_lift_nats"] for r in subset)/len(subset)
        gaps=[x["gap_to_weakest_selected"] for t in final for x in (t["raw_target_scores"] or []) if x["block"] not in t["natural_selected_blocks"]]
        summary["missed_resident_score_gaps"]={"count":len(gaps),"mean":sum(gaps)/len(gaps) if gaps else None,"min":min(gaps) if gaps else None,"max":max(gaps) if gaps else None}
        print(json.dumps(summary),flush=True);receipt.setdefault("summary",[]).append(summary)
        Path(a.out).write_text(json.dumps(receipt,indent=2))
if __name__=="__main__":main()
