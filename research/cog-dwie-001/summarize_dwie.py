"""Evaluate the predeclared DWIE architecture decision gates."""
from pathlib import Path
import json
def main():
    stage=Path(__file__).resolve().parents[1]
    base=stage/'dwie-benchmark/cog-real-relations'
    follow=stage/'dwie-benchmark/cog-real-relations-002'
    a=json.loads((base/'RESULTS.json').read_text())
    b=json.loads((follow/'RESULTS.json').read_text())
    hw=json.loads((follow/'PROFILE.json').read_text())
    assert a['documents']==b['documents']==100
    assert set(map(int,b['fits']))=={107,113,127}
    top=hw[str(max(map(int,hw)))]
    tail_cost=top['latency_ms']['near']['p50']/top['latency_ms']['endpoints']['p50']-1
    d=b['near_minus']['endpoints']
    gates={'recall_at_least_one_point':d['disjoint_sentence_recall']['difference']>=.01,
           'cross_sentence_gain_interval_above_zero':d['disjoint_sentence_recall']['95_pct'][0]>0,
           'loses_no_more_than_one_f1_point':d['F1']['difference']>=-.01,
           'longest_band_cpu_median_overhead_at_most_15_percent':tail_cost<=.15}
    out=dict(default='nearby' if all(gates.values()) else 'endpoint_only',gates=gates,
             baseline_means=a['means'],local_minus_attention=a['local_minus_attention'],
             readout_means=b['means'],near_minus_endpoints=d,longest_doc_band=top,overhead_ratio=tail_cost,
             closure='component decision, not release or persistent-memory qualification')
    (stage/'external/DECISION.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
