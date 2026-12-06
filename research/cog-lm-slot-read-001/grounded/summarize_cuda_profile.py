"""Validate the paired CUDA receipt and summarize exclusive device time."""
import argparse, csv, io, json, math, statistics, zipfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--output',type=Path)
a=p.parse_args()
with zipfile.ZipFile(a.archive) as z:
    assert z.testzip() is None
    assert set(z.namelist())=={'gpu-profile.json','PROFILE.log',*[f'{m}-{t}-ops.csv' for m in ('cog','attention') for t in ('512','768')]}
    j=json.loads(z.read('gpu-profile.json'))
    assert 'RTX PRO 6000' in j['runtime']['device']
    r={'runtime':j['runtime'],'comparisons':{}}
    for t in ('512','768'):
        out={}
        for arm in ('cog','attention'):
            q=j[arm][t]; samples=q['wall_step_seconds']
            assert len(samples)==9 and all(x>0 and math.isfinite(x) for x in samples)
            med=statistics.median(samples); assert med==q['median_seconds']
            assert q['byte_targets_per_step']==8*int(t) and q['peak_allocated_bytes']>0
            rows=list(csv.DictReader(io.StringIO(z.read(f'{arm}-{t}-ops.csv').decode())))
            assert rows and all(float(x['self_device_us'])>=0 for x in rows)
            rows.sort(key=lambda x:float(x['self_device_us']),reverse=True)
            ops=[dict(op=x['op'],calls=int(x['count']),self_ms=float(x['self_device_us'])/1000,
                      counted_flops=int(x['profiler_flops'])) for x in rows]
            total=sum(x['self_ms'] for x in ops)
            # This is the table's operator attribution coverage, not a FLOP utilization fraction.
            visible=sum(x['self_ms'] for x in ops if x['counted_flops']>0)
            out[arm]=dict(median_ms=1000*med,min_ms=1000*min(samples),max_ms=1000*max(samples),
                          targets_per_second=q['byte_targets_per_step']/med,peak_allocated_bytes=q['peak_allocated_bytes'],
                          table_self_device_ms=total,device_time_on_flop_tagged_rows_fraction=visible/total if total else None,
                          top_ops=ops[:12])
        r['comparisons'][t]=dict(**out,paired_median_ratio_cog_to_attention=out['cog']['median_ms']/out['attention']['median_ms'])
o=json.dumps(r,indent=2)+'\n'
if a.output:a.output.write_text(o)
print(o)
