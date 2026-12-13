"""Exact rational adjudication of a captured FP32 multiply-add (no Torch required)."""
import argparse, json, struct
from fractions import Fraction
from pathlib import Path

def fp32_nearest(value):
    # Use float64 only to locate neighbors; exact rational distances decide.
    approximate=struct.unpack('<I',struct.pack('<f',float(value)))[0]
    candidates=[]
    for bits in range(max(0,approximate-2), min(0xffffffff,approximate+2)+1):
        x=struct.unpack('<f',struct.pack('<I',bits))[0]
        candidates.append((abs(Fraction(x)-value), bits & 1, bits, x))
    return min(candidates)[3]

def adjudicate(o):
    a,c0,c1=map(Fraction,(o['a1'],o['c0'],o['c1']))
    exact=c1+a*c0
    product=fp32_nearest(a*c0)
    separate=fp32_nearest(c1+Fraction(product))
    fused=fp32_nearest(exact)
    assert separate==o['observed_eager']
    assert fused==o['observed_inductor']
    return {'method':'Exact rational distances to adjacent FP32 values; ties-to-even',
      'location':o['location'],'rounded_product':product,
      'separately_rounded_multiply_add':separate,'single_rounded_multiply_add':fused,
      'eager_match':True,'inductor_match':True,
      'separate_absolute_error_from_real_arithmetic':float(abs(Fraction(separate)-exact)),
      'fused_absolute_error_from_real_arithmetic':float(abs(Fraction(fused)-exact)),
      'difference':abs(separate-fused),'scope':'Captured prefix element only; not an all-model correction certificate'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operands',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    result=adjudicate(json.loads(args.operands.read_text()))
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
