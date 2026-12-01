"""Fail-closed stage aggregator: incomplete fits cannot be ranked as completed."""
import argparse,json,statistics,hashlib
from pathlib import Path
from train import SCHEDULES, SEEDS
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',type=int,required=True);a=p.parse_args()
 expected={(s,k) for s in SCHEDULES for k in SEEDS};rows={};issues=[]
 for f in sorted(a.input.glob('*/result.json')):
  try:
   r=json.loads(f.read_text());l=r['lock'];key=(l['arm'],l['seed'])
   assert key in expected and key not in rows
   assert r['stage']==a.stage and r['stage_complete'] and r['reload_verified'] and r['targets']==a.stage*12582912 and r['dev']['targets']==5029184
   with (f.parent/'checkpoint.pt').open('rb') as h:assert hashlib.file_digest(h,'sha256').hexdigest()==r['checkpoint_sha256']
   rows[key]=r
  except Exception as e:issues.append({'file':str(f),'error':str(e)})
 for seed in SEEDS:
  group=[r for k,r in rows.items() if k[1]==seed]
  for field in ('frontend_sha256','data','order_sha256','sources','torch','numpy'):
   if len({json.dumps(r['lock'][field],sort_keys=True) for r in group})>1:issues.append({'seed':seed,'mismatch':field})
 summary={'stage':a.stage,'complete':len(rows),'expected':len(expected),'missing':[list(k) for k in sorted(expected-rows.keys())],'issues':issues,'full_horizon_complete':a.stage==8 and len(rows)==48 and not issues,'rows':list(rows.values())}
 if len(rows)==48 and not issues:
  baseline='AAAAAAAA'
  summary['comparison']=[{'arm':s,'mean_bpb':statistics.mean(rows[s,k]['dev']['bpb'] for k in SEEDS),'paired_delta_vs_MHA':[rows[s,k]['dev']['bpb']-rows[baseline,k]['dev']['bpb'] for k in SEEDS]} for s in SCHEDULES]
  summary['comparison'].sort(key=lambda r:r['mean_bpb'])
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(summary,indent=2))
 print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2),flush=True)
 if len(rows)!=48 or issues:raise SystemExit(1)
if __name__=='__main__':main()
