"""Local scheduling and final-panel gating checks; never import the Kaggle driver."""
import ast,json,tempfile,threading,time,types
from pathlib import Path

HERE=Path(__file__).resolve().parent

def main():
    tree=ast.parse((HERE/'driver_template.py').read_text())
    methods=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('worker','final_evaluation')]
    calls=[];updates=[]
    with tempfile.TemporaryDirectory(prefix='cog003-launch-check-') as temporary:
        root=Path(temporary);(root/'fits').mkdir()
        def record(*args,**kwargs):updates.append((args,kwargs))
        class Process:
            pid=123
            def __init__(self,command,**kwargs):
                calls.append((command,kwargs));self.command=command
            def wait(self):
                arm=self.command[self.command.index('--arm')+1]
                until=int(self.command[self.command.index('--until')+1])
                (root/'fits'/f'{arm}-9401.receipt.json').write_text(json.dumps({'steps':until,
                    'exposure':until*4096,'training_complete':until==8192}))
                return 0
        def run(command,**kwargs):
            calls.append((command,kwargs));(root/'fits'/'final_results.json').write_text(json.dumps({
                'status':'completed','steps_per_arm':8192,'additional_training_targets_per_arm':33554432}))
            return types.SimpleNamespace(returncode=0)
        namespace={'Path':Path,'json':json,'time':time,'sys':types.SimpleNamespace(executable='python'),
            'OUT':root,'STATUS':{'arms':['original','independent','pairs','wider'],'jobs_launched_by_this_kernel':0},
            'STAGE_STEPS':2048,'TOTAL_STEPS':8192,'SEED':9401,'SOFT_SECONDS':15300,'HARD_SECONDS':15900,
            'START_MONOTONIC':time.monotonic(),'LOCK':threading.Lock(),'STOP':threading.Event(),'PROCESSES':{},
            'record_worker':record,'write_status':record,'sha':lambda path:'test-hash',
            'subprocess':types.SimpleNamespace(Popen=Process,run=run,TimeoutExpired=TimeoutError,STDOUT=-2)}
        exec(compile(ast.Module(body=methods,type_ignores=[]),'reviewed_driver_functions','exec'),namespace)
        # Missing fits must never invoke the reserved-panel evaluator.
        namespace['final_evaluation'](root,root,root,{})
        assert not calls and updates[-1][1]['final_evaluation']['final_panel_opened'] is False
        # Exercise actual driver stage construction with inert child processes.
        namespace['worker'](0,['original','pairs'],root,root,root,{})
        namespace['worker'](1,['independent','wider'],root,root,root,{})
        expected=[(arm,str(step),str(gpu)) for gpu,arms in [(0,['original','pairs']),(1,['independent','wider'])]
                  for step in [2048,4096,6144,8192] for arm in arms]
        actual=[(c[c.index('--arm')+1],c[c.index('--until')+1],kw['env']['CUDA_VISIBLE_DEVICES']) for c,kw in calls]
        assert actual==expected
        assert all(c[c.index('--total-steps')+1]=='8192' and c[c.index('--retain-every')+1]=='1024' for c,_ in calls)
        assert namespace['STATUS']['jobs_launched_by_this_kernel']==16
        namespace['final_evaluation'](root,root,root,{})
        assert len(calls)==17 and updates[-1][1]['final_evaluation']['phase']=='complete'
        # A partial arm must close the gate even when all other fits are full.
        (root/'fits'/'pairs-9401.receipt.json').write_text(json.dumps({'steps':8191,'exposure':8191*4096,'training_complete':False}))
        namespace['final_evaluation'](root,root,root,{})
        assert len(calls)==17 and updates[-1][1]['final_evaluation']['final_panel_opened'] is False
        result={'passed':True,'optimizer_updates':0,'remote_calls':0,'actual_training':False,
            'checks':['16 deterministic interleaved stage invocations','fixed 8192-step schedule in every invocation',
                      '1024-step retention in every invocation','correct GPU assignment',
                      'no evaluator invocation for missing fits','evaluator invocation only after all full fits',
                      'no evaluator invocation when one arm is partial']}
        (HERE/'LAUNCH_CHECKS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
