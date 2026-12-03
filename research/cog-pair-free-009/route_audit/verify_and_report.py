"""Reaggregate recorded learned-route frequencies and write a concise report."""
from pathlib import Path
import hashlib,json,math
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
r=json.loads((HERE/'ROUTE_COUNTS.json').read_text());assert r['status']=='complete'
assert r['optimizer_updates']==0 and r['scientific_fits']==0 and r['new_panel_specs']==0
assert len(r['panels'])==2 and r['source_files_verified']==18
for name,digest in r['frozen_source_hashes'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
assert hashlib.sha256((HERE/'route_audit.py').read_bytes()).hexdigest()==r['analysis_script_sha256']
for name,panel in r['panels'].items():
 assert len(panel['specs'])==len(panel['episode_breakdown'])==panel['episodes']==32
 assert panel['specs']==[e['spec'] for e in panel['episode_breakdown']]
 assert hashlib.sha256((ROOT/panel['source_file']).read_bytes()).hexdigest()==panel['source_file_sha256']
 assert panel['valid_events']==sum(e['events'] for e in panel['episode_breakdown'])==sum(b['valid_events'] for b in panel['batches'])
 assert panel['padding_events_excluded']==sum(b['padding_events'] for b in panel['batches'])
 assert all(b['chunk128_route_choices_equal_full_batch'] for b in panel['batches'])
 for phase,row in panel['by_phase'].items():
  matrix=sum(np.asarray(e['by_phase'][phase]['joint_role_address_counts']) for e in panel['episode_breakdown'])
  assert np.array_equal(matrix,np.asarray(row['joint_role_address_counts']))
  assert row['roles']['counts']==matrix.sum(1).tolist()
  assert row['addresses_all_events']['counts']==matrix.sum(0).tolist()
  assert row['addresses_direct_selected_only']['counts']==matrix[1:].sum(0).tolist()
  assert row['events']==int(matrix.sum())
  assert row['direct_selected_events']==int(matrix[1:].sum())
 total=sum(np.asarray(row['joint_role_address_counts']) for row in panel['by_phase'].values())
 assert panel['all_events']['joint_role_address_counts']==total.tolist()
 assert panel['all_events']['events']==panel['valid_events']
 assert panel['by_phase']['action']['roles']['counts']==[1056,0,0,0]
verification=dict(status='passed',panels=2,episodes=64,total_valid_events=sum(p['valid_events'] for p in r['panels'].values()),total_padding_excluded=sum(p['padding_events_excluded'] for p in r['panels'].values()),all_phase_joint_counts_reaggregated=True,source_hashes_rechecked=19,action_events=2112,action_background_role0_events=2112)
(HERE/'VERIFICATION.json').write_text(json.dumps(verification,indent=2)+'\n')
labels={'existing_in_distribution':'Prior ID panel','existing_short_family3':'Prior family3 short panel'}
text=f'''# COG009: learned-route diagnostic on trained006 COG

On the two previously inspected diagnostic panels, trained006 COG selected the **background associative role on every one of2,112 action-phase events**. Its direct-slot read/write path was therefore inactive at those events in both COG layers. This is a concrete routing observation, not proof that no earlier direct-memory information influenced the action or that routing alone caused the failed task results.

The analysis reused64 existing teacher-trajectory episode specifications, totaling **{verification['total_valid_events']:,} nonpadding events**. No new panel specifications,008 future-panel observations, fitting or optimizer updates were used. All18 frozen006 source files and the completed COG checkpoint were verified. CPU inference took **{r['wall_seconds']:.2f} seconds** on Torch {r['runtime']['torch']} with one thread.

## What was counted

The controller computes `roles(encoder(observation))` once, splits its20 outputs into4 role logits,8 direct-address logits and8 payload logits, then supplies the same role/address tensors to both layers. We counted the exact hard selections `argmax(softmax(logits))`, excluding padding. The four observable phase bits partitioned every valid event. Chunking the observations into128-event blocks, as in the existing probe, produced identical hard route choices to the full batch.

These routes do not directly consume the native recurrent state. However, the observation includes the current public packet and the previous external-store read receipt. Current-observation routing therefore does not mean that the observation contains no information from memory.

| Role index | Implemented selection |
|---|---|
|0|Background associative delta channel|
|1|Write learned payload to one direct slot|
|2|Read one direct slot|
|3|Write zero to one direct slot|

Role names describe arithmetic, not externally supervised semantic labels. Every event also computes an address argmax, but that address is not selected for direct output/write when role0 is active. The JSON preserves both all-event and direct-selected address distributions; the table below uses direct-selected addresses.

## Observed routing

| Existing panel | Observable phase | Events | Background0 | Payload write1 | Direct read2 | Zero write3 | Direct-selected address counts0–7 |
|---|---|---:|---:|---:|---:|---:|---|
'''
for name,p in r['panels'].items():
 for phase,row in p['by_phase'].items():
  rc=row['roles']['counts'];addr=row['addresses_direct_selected_only']['counts']
  text+=f'| {labels[name]} | {phase} | {row["events"]:,} | {rc[0]:,} | {rc[1]:,} | {rc[2]:,} | {rc[3]:,} | {addr} |\n'
idp=r['panels']['existing_in_distribution'];ood=r['panels']['existing_short_family3']
text+='\n'
for name,p in r['panels'].items():
 overall=p['all_events'];read=p['by_phase']['read'];slot3=read['addresses_direct_selected_only']['counts'][3]
 text+=f'- {labels[name]}: background role0 accounted for **{overall["roles"]["counts"][0]:,}/{overall["events"]:,} ({100*overall["roles"]["fractions"][0]:.2f}%)** of all valid events. During observable read phases, address3 was selected on **{slot3:,}/{read["direct_selected_events"]:,} ({100*slot3/read["direct_selected_events"]:.2f}%)** of direct-selected events.\n'
delay=idp['by_phase']['delay']
text+=f'- In the prior ID panel, **{delay["roles"]["counts"][3]}/{delay["events"]:,} ({100*delay["roles"]["fractions"][3]:.2f}%)** of delay-phase events selected a zero write. This records the update arithmetic; it does not identify what information those learned slots represented or prove that a useful memory was erased.\n'
text+='''
The all-background action routing and concentrated read-phase address distribution are useful targets for controlled follow-up interventions. Frequency alone does not say which route should have been selected. Historical direct-slot outputs can influence later representations/state through the stacked computation, and background memory can still carry information.

## Sparsity and implementation

Hard one-hot selections make the selected role/address sparse. They do **not** make the present eager implementation sparse in executed work. Each layer still computes its recurrent channel, direct-slot sequence, background projections and delta recurrence before applying masks. This diagnostic counts selections; it does not measure saved FLOPs, conditional kernel skipping, latency or GPU memory.

The panels were generated with teacher memory operations, so the observations differ from those on the learned policy's own failed trajectories. These are post hoc diagnostic frequencies for one trained seed, not new task-completion or generalization evidence.

## Provenance and reproduction

There was no `PHASE_PROBE_PANEL.json` file. The explicitly permitted fallback used `ID_PHASE_PROBE_PANEL.json` and `SHORT_DIAGNOSTIC_PANEL.json`. The short panel's specifications also match the `fresh_specs` stored in the prior `PHASE_PROBE.json`.

| Panel | Existing seeds | Families | Delays | Declared specification SHA-256 |
|---|---|---|---|---|
'''
for name,p in r['panels'].items():
 seeds=[s['seed'] for s in p['specs']];families=sorted({s['family'] for s in p['specs']});delays=sorted({s['delay'] for s in p['specs']})
 text+=f'| {labels[name]} | {min(seeds)}–{max(seeds)} | {families} | {delays} | `{p["panel_spec_sha256"]}` |\n'
text+=f'''
Checkpoint SHA-256: `{r['checkpoint_sha256']}`. Its original fit consumed {r['trained_events']:,} nonpadding training events; this diagnostic added zero training exposure.

`ROUTE_COUNTS.json` retains every seed, per-episode/per-phase joint role-address counts, exact batch feature/valid-mask/selection hashes, teacher-batch digests and full source hashes. Reaggregation checked all phase totals against all64 episodes and all four generated batches; **{verification['total_padding_excluded']:,} padded positions** were excluded.

Reproduce: `/tmp/cog003_status_venv/bin/python cog_pair_free_009/route_audit/route_audit.py`. Reaggregate and rebuild this report: `python cog_pair_free_009/route_audit/verify_and_report.py`.
'''
for a,b in [('one of2,112','one of 2,112'),('reused64','reused 64'),('specifications,008','specifications, 008'),('All18','All 18'),('frozen006','frozen 006'),('its20','its 20'),('into4','into 4'),('logits,8','logits, 8'),('and8','and 8'),('role0','role 0'),('address3','address 3'),('all64','all 64'),('into128','into 128')]:text=text.replace(a,b)
(HERE/'ROUTE_REPORT.md').write_text(text)
print(json.dumps(verification))
