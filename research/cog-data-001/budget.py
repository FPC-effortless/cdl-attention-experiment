"""Prospective data and dense-reference compute ledger, not a COG scaling fit."""
import argparse, json, math
from pathlib import Path

def pretrain_inventory(audit):
    if audit.get('status')!='exact_integrity_pass_pending_contamination_audit':
        raise ValueError('requires passed exact-integrity audit')
    entries=[x for x in audit['tokenization_calibration']['per_stage_split']
             if x['stage']=='pretrain' and x['split']=='train']
    if len(entries)!=1: raise ValueError('expected one pretraining train inventory')
    e=entries[0]
    b,t=e['utf8_bytes'],e['bpe_content_tokens']
    if type(b)!=int or type(t)!=int or min(b,t)<=0: raise ValueError('invalid corpus counts')
    return b,t

def plan(audit, sizes=(1_000_000,10_000_000,32_000_000), ratios=(20,100,300)):
    b,t=pretrain_inventory(audit)
    cells=[]
    for n in sizes:
        for ratio in ratios:
            if type(n)!=int or type(ratio)!=int or min(n,ratio)<=0: raise ValueError('invalid planning grid')
            d=n*ratio
            bytes_target=(d*b+t-1)//t
            cells.append({'parameters_reference':n,'reference_content_tokens_per_parameter':ratio,
                          'subword_content_targets_reference':d,'utf8_byte_targets_equivalent':bytes_target,
                          'existing_corpus_equivalent_passes_if_reused':d/t,
                          'additional_unique_document_token_inventory_needed_for_one_pass':max(0,d-t),
                          'dense_subword_6ND_reference_flops':6*n*d,
                          'actual_cog_training_flops':None,'actual_gpu_hours':None})
    return {'status':'prospective_budget_not_training_admission',
            'inventory':{'utf8_bytes':b,'bpe_content_tokens':t,'measured_bytes_per_content_token':b/t},
            'grid':cells,'limitations':['reference ratios are not fitted optima',
            'byte targets are content-equivalent, not native packed loss targets',
            'document inventory is exact-deduplicated, not unique byte substrings',
            'one-pass inventory shortfall is not a recommendation to repeat the corpus',
            '6ND is a dense subword reference, not a measured cost for any model',
            'no GPU resource or recipe approval follows from this ledger']}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('audit',type=Path); p.add_argument('--out',required=True,type=Path)
    p.add_argument('--sizes',nargs='+',type=int,default=[1000000,10000000,32000000])
    p.add_argument('--ratios',nargs='+',type=int,default=[20,100,300])
    args=p.parse_args()
    result=plan(json.loads(args.audit.read_text()),args.sizes,args.ratios)
    args.out.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__': main()
