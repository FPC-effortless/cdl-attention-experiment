"""Run the missing 1024-byte compiled panel in separate Python processes.

Use a new output directory on the original Blackwell CUDA notebook.
No automatic reruns, no fallback to eager/CPU, no compiler limit increases.
"""
import argparse
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--repeats',type=int,default=11)
    a=p.parse_args()
    if a.repeats<11:p.error('At least 11 synchronized samples required')
    out=a.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=False)
    arms=['native','rotation','anisotropic']
    random.Random(173).shuffle(arms)
    script=Path(__file__).resolve().with_name('benchmark_isolated.py')
    report={'scope':'isolated compiled Blackwell systems retest; no training quality claim','order':arms,'arms':{},'comparisons':{}}
    def save():
        (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    for arm in arms:
        raw=out/(arm+'.json')
        cmd=[sys.executable,str(script),'--device','cuda','--compile','--arm',arm,'--lengths','1024','--batches','1','--repeats',str(a.repeats),'--output',str(raw)]
        with (out/(arm+'.log')).open('w') as log:
            run=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=False)
        record={'command':cmd,'exit_code':run.returncode,'status':'failed','raw_file':raw.name}
        report['arms'][arm]=record
        try:
            data=json.loads(raw.read_text())
            rows=data['rows']
            if len(rows)!=1:raise ValueError('Expected exactly one row')
            row=rows[0]
            record.update(hardware=data['hardware'],torch=data['torch'],source_sha256=data['source_sha256'],row=row)
            config=data['config']
            if run.returncode or row['status']!='complete':raise ValueError('Worker did not complete')
            if data['device']!='cuda' or not config['compile'] or row['mode']!=arm or not row['optimized'] or row['length']!=1024 or row['batch']!=1:
                raise ValueError('Unmatched arm configuration')
            if 'Blackwell' not in data['hardware'] or '6000' not in data['hardware']:
                raise ValueError('Not the original target GPU class')
            for metric in ('prefill','decode','training_step'):
                x=row[metric]
                vals=x['raw_ms']
                if len(vals)!=a.repeats or not all(math.isfinite(v) and v>0 for v in vals):
                    raise ValueError('Invalid timing samples')
                if not math.isclose(x['p50_ms'],statistics.median(vals),rel_tol=1e-9) or not math.isclose(x['p95_ms'],sorted(vals)[math.ceil(.95*len(vals))-1],rel_tol=1e-9):
                    raise ValueError('Summary mismatch')
            record['status']='complete'
        except (OSError,ValueError,KeyError,TypeError) as e:
            record['error']=str(e)
        save()
    base=report['arms']['native']
    for arm in ('rotation','anisotropic'):
        row=report['arms'][arm]
        if base['status']!='complete' or row['status']!='complete':continue
        if any(row[k]!=base[k] for k in ('hardware','torch','source_sha256')):continue
        ratio={metric:row['row'][metric]['p50_ms']/base['row'][metric]['p50_ms'] for metric in ('prefill','decode','training_step')}
        report['comparisons'][arm]={'p50_ratios':ratio,'prefill_decode_5pct_gate':ratio['prefill']<=1.05 and ratio['decode']<=1.05}
    save()
    print(json.dumps(report,indent=2))
    return 0 if len(report['comparisons'])==2 else 1

if __name__=='__main__':
    sys.exit(main())
