"""Future GPU-only, from-scratch 008 fits using the unchanged 006 training loop.

Importing this module does not train or submit a job. Original-loss mode is an
explicit control. The only numerical training change in balanced mode is the
payload-group normalization defined in losses.py.
"""
from dataclasses import asdict,dataclass
import hashlib
import json
from pathlib import Path

from baseline import training,models
from losses import ObservablePhaseLoss,REGIMES

ROOT=Path(__file__).resolve().parent
ORIGINAL_SOURCE_MANIFEST=training.source_manifest
ORIGINAL_IDENTITY=training.identity_for
ORIGINAL_BUILD=models.build_model

@dataclass(frozen=True)
class RepairConfig(training.TrainConfig):
    final_panel_seed:int=606_140_000
    loss_regime:str='balanced_payload'

def source_manifest():
    result={'006/'+key:value for key,value in ORIGINAL_SOURCE_MANIFEST().items()}
    for name in ('baseline.py','losses.py','train_repair.py','evaluate_repair.py',
                 'STUDY_CONFIG.json','future_panel.json','PROSPECTIVE_REPAIR.md'):
        result['008/'+name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    return result

def identity_for(config):
    # ORIGINAL_IDENTITY resolves source_manifest through its baseline module.
    result=ORIGINAL_IDENTITY(config)
    result['protocol']='cog-agent-memory-008-loss-only-v1'
    result['source_hashes']=source_manifest()
    result['loss_change']=dict(regime=config.loss_regime,
        payload_update_copy_coefficient=.5 if config.loss_regime=='balanced_payload' else None,
        payload_action_scope_coefficient=.5 if config.loss_regime=='balanced_payload' else None,
        normalize='per active group within each existing TBPTT optimizer chunk',
        absent_group='zero; other coefficient is not renormalized',
        all_other_heads='unchanged',class_weights='none',extra_model_inputs='none')
    return result

def validate_recipe(config):
    frozen=json.loads((ROOT/'STUDY_CONFIG.json').read_text())
    expected={name:frozen[name] for name in ('seed','batch_size','tbptt','learning_rate',
        'weight_decay','clip_norm','data_seed','train_delays','train_families')}
    expected.update(decisions=frozen['decisions_per_arm'],ff_width=256,engineering=False)
    actual=asdict(config)
    for name,value in expected.items():
        supplied=list(actual[name]) if isinstance(actual[name],tuple) else actual[name]
        if supplied!=value:
            raise ValueError(f'008 preregistered recipe mismatch for {name}')
    if config.arm not in frozen['arms']:raise ValueError('Unregistered arm')
    if isinstance(config,RepairConfig) and (config.final_panel_seed!=606140000 or
        tuple(config.final_delays)!=(0,64,256,1024,4096) or config.final_sessions_per_delay!=16):
        raise ValueError('008 future panel configuration changed')

def train(config,output,device='cuda:0',resume=None,max_seconds=9000.,
          checkpoint_every=100,max_updates=None):
    if config.arm not in ('cog','gru'):
        raise ValueError('008 preregisters COG and GRU only')
    if not config.engineering:validate_recipe(config)
    controller=ObservablePhaseLoss(config.loss_regime)
    def build(*args,**kwargs):
        model=ORIGINAL_BUILD(*args,**kwargs)
        model.register_forward_pre_hook(controller.capture)
        return model
    previous={name:getattr(training,name) for name in
        ('build_model','supervised_loss','source_manifest','identity_for')}
    try:
        training.build_model=build
        training.supervised_loss=controller
        training.source_manifest=source_manifest
        training.identity_for=identity_for
        return training.train(config,output,device,resume,max_seconds,checkpoint_every,max_updates)
    finally:
        for name,value in previous.items(): setattr(training,name,value)

if __name__=='__main__':
    parser=training.parser()
    parser.description='Prepared future008GPUfit; this does not submit an external job.'
    parser.add_argument('--loss-regime',choices=REGIMES,default='balanced_payload')
    args=parser.parse_args()
    config=RepairConfig(args.arm,seed=args.seed,decisions=args.decisions,
        batch_size=args.batch_size,tbptt=args.tbptt,
        train_families=tuple(args.train_families),train_delays=tuple(args.train_delays),
        engineering=args.engineering,loss_regime=args.loss_regime)
    train(config,args.output,args.device,args.resume,args.max_seconds,
          args.checkpoint_every,args.max_updates)
