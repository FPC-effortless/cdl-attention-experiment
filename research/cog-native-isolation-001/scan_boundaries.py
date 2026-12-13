"""Conditional real-capture compiler probes; not full-graph causal attribution.

Every probe shares identical recorded inputs. Returning intermediate tensors can
change fusion; findings describe these isolated expressions, not a proof of the
first transformed operation in the original complete compiled scan.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import isolate as iso


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--strict',action='store_true')
    args=p.parse_args()
    if args.output.exists():p.error('Refusing to overwrite evidence')
    iso.verify_sources();iso.load_runtime(args.strict)
    torch,pf,rt=iso.torch,iso.pf,iso.rt
    from tensor_capture import restore_tensor
    report={'status':'failed','qualification_passed':False,
            'capture_sha256':iso.digest(args.capture),
            'scope':'Isolated real-input expressions; compiler fusion may differ from original whole scan',
            'environment':iso.ni.execution_environment(),'pid':os.getpid(),'probes':{}}
    try:
        saved=iso.load(args.capture)
        if saved.get('schema_version')!=2 or saved.get('corpus_sha256')!=iso.CORPUS:
            raise ValueError('Unrecognized capture provenance')
        for path,expected in saved['source_sha256'].items():
            if iso.digest(iso.ROOT/'research'/path)!=expected:
                raise ValueError('Capture source changed: '+path)
        def restore(key):
            v=saved[key]
            return None if v is None else restore_tensor(v,saved['layouts'][key],
                device='cuda',dtype=torch.float32,requires_grad=False)
        z,a,s=restore('z'),restore('a'),restore('s')
        c=((1-a)*z).unflatten(-1,(-1,2))
        ap=a.unflatten(-1,(-1,2))
        sp=torch.zeros_like(c[:,0]) if s is None else s.unflatten(-1,(-1,2))
        b,t,pairs,_=ap.shape
        if t%64:raise ValueError('These local/chunk probes require the frozen divisible-by-64 shape')
        aa,cc=rt.prefixes(ap.reshape(b,t//64,64,pairs,2),c.reshape(b,t//64,64,pairs,2),True)
        probes=[
            ('retention_complement',lambda x:1-x,(a,)),
            ('payload_multiply',lambda x,y:x*y,(1-a,z)),
            ('combined_innovation',lambda x,y:(1-y)*x,(z,a)),
            ('local_prefixes',lambda x,y:rt.prefixes(x,y,True),
                (ap.reshape(b,t//64,64,pairs,2),c.reshape(b,t//64,64,pairs,2))),
            ('chunk_prefixes',lambda x,y:rt.prefixes(x,y,True),(aa[:,:,-1],cc[:,:,-1])),
            ('affine_forward',lambda x,y,state:rt.affine(x,y,state,True,64),(ap,c,sp)),
            ('whole_scalar_forward',lambda x,y,state:rt.scalar_scan(x,y,state),(z,a,s)),
        ]
        def first_difference(x,y,prefix=''):
            if isinstance(x,torch.Tensor):
                bad=x.ne(y)
                if bad.any():
                    idx=tuple(bad.nonzero()[0].tolist())
                    return {'tensor':prefix,'index':list(idx),'eager':float(x[idx]),
                            'other':float(y[idx]),'abs_error':float((x[idx].double()-y[idx].double()).abs())}
                return None
            for i,(u,v) in enumerate(zip(x,y)):
                row=first_difference(u,v,prefix+'/'+str(i))
                if row is not None:return row
            return None
        with torch.no_grad():
            for label,fn,inputs in probes:
                reference=pf.cpu_tree(fn(*inputs)); results={}
                for backend in ('eager','aot_eager','inductor'):
                    compiled=torch.compile(fn,backend=backend,fullgraph=True)
                    other=pf.cpu_tree(compiled(*inputs));checks={};exact={}
                    pf.compare(reference,other,label,checks,iso.ATOL,iso.RTOL)
                    pf.compare(reference,other,label,exact,0,0)
                    results[backend]={'legacy':checks,'exact':iso.ni.summarize_checks(exact),
                                      'first_difference':first_difference(reference,other)}
                report['probes'][label]=results
                iso.write_json(args.output,report)
        report['status']='complete'
    except Exception:
        report['error']=traceback.format_exc()
    iso.write_json(args.output,report)
    return 0 if report['status']=='complete' else 1


if __name__=='__main__':sys.exit(main())
