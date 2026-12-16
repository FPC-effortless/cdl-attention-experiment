"""TrainLab adapter; no review or adequacy observations are invented."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
from trainlab.research_adequacy import recipe_identity
ROOT=Path(__file__).resolve().parent
ARMS=('native-lm','full-lm','facpa-lm','native-focus','full-focus','facpa-focus','tiered-focus')
SEEDS=(17,29,43)
SQUAD='7b6d24c440a36b6815f21b70d25016731768db1f'
WIKI='b08601e04326c79dfdd32d625aee71d232d685c3'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def recipe(arm,seed):
    stem=f'{arm}-{seed}';contract=f'reviewed/{stem}.json'
    cfg=dict(schema='trainlab.experiment.v1',execution_purpose='research',name='FACPA-006 '+stem,description='Fixed-budget paired full-size language and memory utilization comparison. Partial runs do not meet exposure.',command=['python','trainlab_entry.py','execute',arm,str(seed)],seed=seed,timeout_seconds=19600,source_kind='AUTHENTIC_CANDIDATE',split_identity=f'WikiText:{WIKI}/SQuAD:{SQUAD}/publisher-train-validation',inputs=['train.py','source-pinned.json','trainlab_entry.py','protocol.json'],artifacts=['checkpoint.pt','identity.json','status.json','events.jsonl','evaluation.json','executed-adequacy.json'],metrics={'bpb':'min','answer_bpb':'min','answer_accuracy':'max','bank_ablation_bpb':'max'},budget={'target_bytes':25000000,'learned_parameters_target':17000000,'context_bytes':2048})
    p=ROOT/contract
    if p.is_file():
        cfg['inputs'].append(contract)
        cfg['research_adequacy']={'file':contract,'sha256':digest(p)}
    out=ROOT/f'recipe-{stem}.json';write(out,cfg)
    return out
def execute(arm,seed):
    out=Path(os.environ['TRAINLAB_OUTPUT_DIR']).resolve()
    assert int(os.environ['TRAINLAB_SEED'])==seed
    cfg=json.loads((ROOT/f'recipe-{arm}-{seed}.json').read_text())
    # Actual training program; no downsized fallback. Its output preserves partial evidence.
    subprocess.run([sys.executable,str(ROOT/'train.py'),'--arm',arm,'--seed',str(seed),'--squad-revision',SQUAD,'--out',str(out),'--seconds','17400','--device','cpu'],check=True,cwd=ROOT)
    ident=json.loads((out/'identity.json').read_text());status=json.loads((out/'status.json').read_text())
    ev=json.loads((out/f"final-{status['targets']}.json").read_text())
    assert ident['arm']==arm and ident['seed']==seed and ident['context']==2048
    assert ident['wiki_revision']==WIKI and ident['squad_revision']==SQUAD
    write(out/'evaluation.json',ev)
    write(out/'metrics.json',{k:ev[k] for k in cfg['metrics']})
    # These are trainer-emitted counters, NOT independent measurement or reviewer approval.
    write(out/'executed-adequacy.json',dict(schema='trainlab.execution-adequacy-observations.v1',recipe_sha256=recipe_identity(cfg),inputs={n:digest(ROOT/n) for n in cfg['inputs'] if n!=cfg['research_adequacy']['file']},producer={'file':'trainlab_entry.py','sha256':digest(ROOT/'trainlab_entry.py')},observations={'parameters':ident['parameters'],'context_bytes':ident['context'],'committed_targets':status['targets'],'committed_updates':status['steps'],'evaluated_answer_bytes':ev['qa_answer_bytes'],'evaluated_language_bytes':ev['validation_bytes'],'active_seconds':status['active_seconds']}))
    if status['targets']!=25000000:raise SystemExit('Incomplete training segment; preserve checkpoint, no claim')
if __name__=='__main__':
    action,arm,seed=sys.argv[1:];seed=int(seed)
    assert arm in ARMS and seed in SEEDS
    if action=='prepare':print(recipe(arm,seed))
    elif action=='execute':execute(arm,seed)
    else:raise ValueError(action)
