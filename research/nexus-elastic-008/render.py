import json
x=json.load(open('RESULTS.json'));f=json.load(open('FITS.json'));a=x['aggregate'];p=a['dwie'];m=p['mean_bpb']
names={'dev':'DWIE development','dwie':'DWIE official test','news':'CLARK-News','technical':'Technical documentation'}
gain={k:m[k]-m['history'] for k in ('main','local')}
w=sum(all(v['history']<v[k] for k in gain) for v in p['per_seed'].values())
gate=min(gain.values())>=.02 and w>=2 and all(a[g]['mean_bpb']['history']<=a[g]['mean_bpb'][k]+.02 for g in ('news','technical') for k in gain)
print('# NEXUS-ELASTIC-008: does history add anything to branch dropout?\n')
print('**Gate passed; stage an independent COG replication, not deployment.**' if gate else '**Gate failed; do not promote this dropout scaffold to COG or W-SPU.**')
print("""
The original SCAFFOLD-006 did not give its current-byte branch the same training dropout as its associative branch. This study adds that comparison on verified real-text splits. It preserves the original equations, loss path, sequence-level 50% dropout, 32-byte half-life and optimizer; it does not rerun the original private transcript training. Every seed's three arms used identical initialization, byte windows and dropout draws. The plain arm ignores the draws. Same deployed architecture (embedding, GRU, linear prediction head only). The branch-free checkpoints cannot run the extra branch. This is a shared-head dropout study, distinct from the earlier [auxiliary-loss comparison](https://github.com/FPC-effortless/cdl-attention-experiment/blob/5b06f34c306ac3820ae1e063413ce165fccebeb5/research/nexus-asymmetry-006/REPORT.md).

| Corpus | Plain | Current-byte + dropout | History + dropout |
|---|---:|---:|---:|""")
for g,z in a.items():
 r=z['mean_bpb'];print(f"| {names[g]} | {r['main']:.5f} | {r['local']:.5f} | {r['history']:.5f} |")
print(f"\nBits per byte (lower is better). Using signed improvement, history gained {gain['local']:+.5f} BPB against matched local dropout and {gain['main']:+.5f} against plain training on the primary holdout, beating both on {w}/3 seeds.")
for k,v in p['history_gain_doc_bootstrap95'].items():print(f"- History versus {k}: descriptive document bootstrap 95% interval [{v[0]:+.5f}, {v[1]:+.5f}], conditional on these seeds.")
print(f"""
Nine completed CPU fits, {x['targets_per_fit']:,} byte prediction presentations per fit; {x['targets_per_fit']*9:,} total. Training used 614 original-text DWIE articles. The full 100-document official test had {p['n']:,} targets per model. The 48 CLARK and five technical documents were fixed transfer panels, not unseen programme-wide. [DWIE custody and source](https://github.com/FPC-effortless/cdl-attention-experiment/tree/c86e14bc4577a4948f95c6e83bde934649cd6bfb/research/cog-dwie-001); [CLARK data](https://github.com/belindal/ERASE/tree/b93f898780b3cf40fedd4e9a00c51af9a27688bc/CLARK_news/full); technical source URLs pinned in the bundle.

Across seeds, {', '.join(str(next(t['dropped'] for t in f if t['seed']==s)) for s in (17,29,43))} of 1,920 sequences per fitted dropout model had the branch disabled. Active parameters per training arm: {f[0]['active_params']:,} plain, {f[1]['active_params']:,} current, {f[2]['active_params']:,} history. These are not compute-matched; median optimizer-loop seconds: {x['seconds_median']['main']:.2f}, {x['seconds_median']['local']:.2f}, {x['seconds_median']['history']:.2f}. All deployments contain {x['params_deployed']:,} parameters, {x['state_bytes']} raw carried-state bytes; no latency or chip result. Real-document batched-vs-serial maximum BPB difference {max(z['batch_error_bpb'] for z in f):.3g}. Open-answer correction, retention and actual COG remain unmeasured here. No corpus text is redistributed.

Regardless of the generic dropped-branch idea, do not infer persistent memory or claim savings from this byte-prediction comparison. The next programme step remains the already pinned [real-source COG revision evaluation](https://github.com/FPC-effortless/cdl-attention-experiment/blob/8260b2e64feef9bb0749fea6891f4b277af62ff2/research/cog-clark-intake-001/REPORT.md).
""")
