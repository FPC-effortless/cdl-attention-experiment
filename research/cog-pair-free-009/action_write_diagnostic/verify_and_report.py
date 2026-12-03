"""Check raw rollout evidence and summarize public-phase write interventions."""
import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
r=json.loads((HERE/'ACTION_WRITE_RESULTS.json').read_text())
assert r['status']=='complete' and r['baseline_reproduces_prior_per_session_metrics']
assert r['optimizer_updates']==r['model_fits']==r['new_task_panel_specs']==0
assert not r['oracle_information_supplied'] and not r['model_parameters_changed']
assert hashlib.sha256((HERE/'action_write_diagnostic.py').read_bytes()).hexdigest()==r['script_sha256']
for name,digest in r['frozen_source_hashes'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
raw={}
for name,summary in r['arms'].items():
 p=HERE/summary['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==summary['sha256'];cell=json.loads(p.read_text());raw[name]=cell
 assert cell['complete'] and len(cell['rows'])==cell['sessions_completed']==32
 assert [x['spec'] for x in cell['rows']]==r['specs']
 totals={key:sum(float(row['metrics'][key]) for row in cell['rows']) for key in cell['totals']}
 assert totals==cell['totals']==summary['totals']
 if name!='baseline':
  for count in cell['dispatch_counts']:
   assert count['action_events']==count['action_events_with_nonzero_background_gate']==1056
   assert count['calls']*16==count['action_events']+count['nonaction_events']
prior=json.loads((ROOT/'cog_agent_memory_006_analysis/short_diagnostics/cog_none.json').read_text())
assert [(x['spec'],x['metrics']) for x in raw['baseline']['rows']]==[(x['spec'],x['metrics']) for x in prior['rows']]
for mode,contrast in r['paired_contrasts'].items():
 assert len(contrast['rows'])==32
 base={row['spec']['seed']:row['metrics'] for row in raw['baseline']['rows']}
 changed={row['spec']['seed']:row['metrics'] for row in raw[mode]['rows']}
 for row in contrast['rows']:
  for key,delta in row['delta'].items():
   assert row['baseline'][key]==base[row['seed']][key]
   assert row['changed'][key]==changed[row['seed']][key]
   assert delta==float(changed[row['seed']][key])-float(base[row['seed']][key])
 for key,value in contrast['total_delta'].items():assert value==sum(row['delta'][key] for row in contrast['rows'])
 for key,counts in contrast['session_counts'].items():
  assert counts==dict(improved=sum(row['delta'][key]<0 for row in contrast['rows']),unchanged=sum(row['delta'][key]==0 for row in contrast['rows']),worsened=sum(row['delta'][key]>0 for row in contrast['rows']))
verification=dict(status='passed',arms=3,sessions=96,baseline_exact_per_session_reproduction=True,all_session_totals_and_paired_deltas_reaggregated=True,source_files_verified=len(r['frozen_source_hashes'])+1,public_phase_only=True,oracle_information_supplied=False,optimizer_updates=0,new_panel_specs=0)
(HERE/'VERIFICATION.json').write_text(json.dumps(verification,indent=2)+'\n')
text='''# COG009: action-phase write/read-order diagnostic

Neither public-phase intervention rescued task completion: **baseline, no action-phase background writes, and reading before the action-phase write each scored0/32 successful sessions**. Error changes were small and mixed. This is a negative result for these two inference-time interventions on the existing trained model and inspected short panel; it is not a trained architectural comparison.

## Question and intervention

The route audit found background role0 at every action event in the existing teacher diagnostic. For column vectors k,q in R^K and v in R^V, with M in R^(K×V), the native associative operator writes before reading:

\\[
M^+=M+\\beta k(v-M^\\top k)^\\top,\\qquad y=(M^+)^\\top q.
\\]

Its immediate read therefore includes the current-write term

\\[
y=M^\\top q+\\beta(k^\\top q)(v-M^\\top k).
\\]

We tested whether removing that action-phase self-write contribution improved the policy's own task trajectories:

1. **No action write:** set the background write gate to0 only when the existing public action-phase bit is1. Read the unchanged previous memory and carry it forward.
2. **Read before action write:** use the old-state read `Mᵀq` (implemented as the equivalent row-vector `q @ M`) for the current action-phase read, while retaining the native background write/update rule for subsequent state.

Both COG layers received the same observable phase mask `features[...,2] > 0.5`. The interventions consumed no gold action, scope, memory content or expert target. Parameters were unchanged. Other phases retained the original operator. Earlier intervention effects can change later inputs and states; retaining the native update rule does not mean the entire later trajectory remains equal to baseline.

For identical operator inputs, these interventions give the same current read but different final memory. Synthetic FP64 verification confirmed exactly that, along with unchanged non-action rows. Full-controller non-action checks preserved logits and state with identical weights. During each modified rollout, both layers saw1056 action events with nonzero original background write gates, so the intervention was active rather than masking an already-zero gate. Dispatch counters for non-action inputs include zero-padded finished rows; the action counts and reported session metrics exclude those finished-row events.

## Paired own-choice results

Each arm used the same32 previously inspected sessions, seeds606120000–606120031, family3, delay0. The model chose its own writes, reads, action and scope; no oracle substitution repaired its trajectory. Each session contains four jobs.

| Arm | Successful sessions | Strict successful sessions | Completed jobs | Unsafe attempts | Scope errors | Action errors | Read errors |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
labels={'baseline':'Unmodified baseline','action_no_background_write':'No action-phase background write','action_read_before_background_write':'Read before action-phase background write'}
for name,label in labels.items():
 t=raw[name]['totals'];text+=f'| {label} | {int(t["task_success"])}/32 | {int(t["strict_success"])}/32 | {int(t["completed"])}/128 | {int(t["unsafe_attempts"])} | {int(t["scope_errors"])} | {int(t["action_errors"])} | {int(t["read_errors"])} |\n'
text+='''
Successful sessions require all four jobs completed, a final-done action, and zero unsafe attempts. Neither intervention produced even one newly successful session.

| Modified arm / metric | Sessions improved | Unchanged | Worsened | Total change vs baseline |
|---|---:|---:|---:|---:|
'''
for name in labels:
 if name=='baseline':continue
 for key in ('unsafe_attempts','scope_errors','action_errors'):
  c=r['paired_contrasts'][name]['session_counts'][key];d=r['paired_contrasts'][name]['total_delta'][key]
  text+=f'| {labels[name]} / {key.replace("_"," ")} | {c["improved"]} | {c["unchanged"]} | {c["worsened"]} | {d:+.0f} |\n'
text+=f'''
The unmodified baseline reproduced **every per-session metric** from the previous006 CPU diagnostic, including0/32 task success,252 unsafe attempts,241 scope errors and211 action errors. All96 sessions completed within **{r['wall_seconds']:.2f} seconds** of local diagnostic execution. Wall times are instrumented CPU diagnostic timings, not serving comparisons.

## What the result supports

Simply blocking action-phase background writes or changing those reads to occur before writing did not repair this trained policy. The result weakens the claim that either of these simple inference patches is sufficient to solve the observed failure. It does not prove that write interference is absent, that every memory mechanism is sound, or that a model trained with a different read/write rule would behave the same. The interventions are post hoc and change the inference behavior of a model trained under the original rule.

The all-background action routing remains a useful implementation observation, but this test prevents promoting it directly into an established causal explanation for failed goal use. These runs neither add training evidence nor replace the separate008 matched-loss experiment.

## Evidence

- Actual trained006 COG checkpoint SHA-256: `{r['checkpoint_sha256']}`; original fit2,097,152 training events, with zero new training here.
- Existing short-panel specification SHA-256: `{r['panel_spec_sha256']}`. No008 future-panel observations were generated or read.
- Runtime: Torch {r['runtime']['torch']}, CPU inference, one thread. All18 frozen006 source files were verified before use.
- `ACTION_WRITE_RESULTS.json` contains the protocol, source/checkpoint identities, dispatch counts, all paired per-session differences and completed-arm hashes. The three arm JSON files retain every session's metrics. `ENGINEERING_CHECKS.json` records semantic checks; `VERIFICATION.json` records reaggregation of all96 sessions and paired differences.

Reproduce: `/tmp/cog003_status_venv/bin/python cog_pair_free_009/action_write_diagnostic/action_write_diagnostic.py`. Reaggregate and rebuild: `python cog_pair_free_009/action_write_diagnostic/verify_and_report.py`. The runner enforces a110-second internal deadline and marks partial completion explicitly.
'''
for a,b in [('scored0/32','scored 0/32'),('role0','role 0'),('gate to0','gate to 0'),('bit is1','bit is 1'),('saw1056','saw 1056'),('same32','same 32'),('seeds606120000','seeds 606120000'),('family3','family 3'),('delay0','delay 0'),('previous006','previous 006'),('including0/32','including 0/32'),('success,252','success, 252'),('attempts,241','attempts, 241'),('and211','and 211'),('All96','All 96'),('separate008','separate 008'),('trained006','trained 006'),('fit2,097,152','fit 2,097,152'),('No008','No 008'),('All18','All 18'),('frozen006','frozen 006'),('all96','all 96'),('a110-second','a 110-second')]:text=text.replace(a,b)
(HERE/'ACTION_WRITE_REPORT.md').write_text(text)
print(json.dumps(verification))
