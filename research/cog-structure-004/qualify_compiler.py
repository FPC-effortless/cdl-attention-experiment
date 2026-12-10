"""Run the unchanged native qualification gate with an explicit compiler policy.

The baseline preflight file, architecture, optimizer, inputs, and tolerances are
not edited. The policy applies to every torch.compile call in this process.
"""
import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cog-structure-003'))
import preflight as pf


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation-jsonl',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error('Refusing to overwrite gate evidence')
    policy=args.output.with_suffix('.compiler-policy.json')
    policy.parent.mkdir(parents=True,exist_ok=True)
    with policy.open('x') as handle:
        json.dump({'policy':'no_contraction','torch_compile_options':{'emulate_precision_casts':True},
                   'gate_source_sha256':pf.digest(Path(pf.__file__)),
                   'wrapper_source_sha256':pf.digest(Path(__file__)),
                   'scope':'Unmodified native two-update, checkpoint, carry, decode gate',
                   'torch':str(torch.__version__)},handle,indent=2)
    original=torch.compile
    def controlled(fn=None,**kwargs):
        if kwargs.get('options'):raise ValueError('Unexpected existing compiler override')
        kwargs['options']={'emulate_precision_casts':True}
        return original(fn,**kwargs)
    argv=sys.argv
    try:
        torch.compile=controlled
        sys.argv=[str(pf.__file__),'--arm','native','--gain','0',
            '--validation-jsonl',str(args.validation_jsonl),
            '--sha256','002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca',
            '--corpus-revision','b08601e04326c79dfdd32d625aee71d232d685c3',
            '--batch','4','--length','2048','--seed','9301','--lr','0.0001',
            '--atol','0.00001','--rtol','0.001','--delta-atol','0.0000001','--delta-rtol','0.005',
            '--output',str(args.output)]
        return pf.main()
    finally:
        torch.compile=original
        sys.argv=argv


if __name__=='__main__':sys.exit(main())
