"""전체 입력 barrier 및 GPU별 독립 코호트 실행·완결성 집계."""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import pandas as pd
from .io import ROOT, new_run, status, write_json, hash_obj, hash_file, code_files, freeze_outputs
from .inputs import ensure

def slots(config, stage, gpu_ids=None, cpu_workers=1):
    if cpu_workers < 1: raise ValueError('cpu-workers must be positive')
    if stage=='split' or config['teacher_backend']=='fixture_logistic' or config['training']['teacher_device']=='cpu':
        return [{'device':'cpu','token':'','index':i} for i in range(cpu_workers)]
    import torch
    count = torch.cuda.device_count()
    ids = list(range(count)) if gpu_ids is None else [int(v) for v in gpu_ids.split(',')]
    if not ids or len(ids)!=len(set(ids)) or any(i<0 or i>=count for i in ids):
        raise ValueError(f'No usable selected CUDA GPU; visible GPU count={count}, requested={ids}')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    tokens = [v.strip() for v in visible.split(',')] if visible else [str(i) for i in range(count)]
    result = []
    for i in ids:
        prop = torch.cuda.get_device_properties(i)
        with torch.cuda.device(i): free,total = torch.cuda.mem_get_info()
        # Scheduling gate only: never reduce scientific context/ensemble/sample settings.
        if free < 20*1024**3:
            if gpu_ids is not None: raise ValueError(f'GPU {i} has only {free/1024**3:.1f} GiB free; current full context requires validation or a free GPU')
            continue
        result.append({'device':'cuda','token':tokens[i],'visible_index':i,
                       'name':prop.name,'total_bytes':total,'free_bytes_at_dispatch':free})
    if not result: raise ValueError('No CUDA GPU with verified memory headroom; existing GPU jobs must finish before this experiment starts')
    return result

def atomic_status(root, **value):
    path=root/'coordination_status.json';temporary=root/'.coordination_status.tmp'
    write_json(temporary,{'updated_at':datetime.now().astimezone().isoformat(),**value})
    os.replace(temporary,path)

def spawn(root, c, task, slot, stage):
    ds,variant=task
    label=f'{ds}_{variant}'
    task_index=[(d,v) for d in c['datasets'] for v in c['cohort_variants'][d]].index(task)
    # Keep paths short on Windows; nested group/worker directories can exceed MAX_PATH.
    child=ROOT/'runs'/(root.name.removesuffix('_g')+f'_w{task_index}')
    local=deepcopy(c);local['datasets']=[ds];local['cohort_variants'][ds]=[variant]
    config_path=root/'worker_configs'/f'{label}.json';write_json(config_path,local)
    logs=root/'worker_logs';logs.mkdir(exist_ok=True)
    stdout_path=logs/f'{label}_stdout.log';stderr_path=logs/f'{label}_stderr.log'
    stdout=stdout_path.open('x',encoding='utf-8');stderr=stderr_path.open('x',encoding='utf-8')
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=slot['token'],PYTHONUNBUFFERED='1',PYTHONUTF8='1',MPLBACKEND='Agg')
    args=[sys.executable,'-u',str(ROOT/'run_revision.py'),'--config',str(config_path),
          '--internal-worker','--output-run',str(child),'--stage',stage]
    try:
        process=subprocess.Popen(args,cwd=ROOT,env=env,stdout=stdout,stderr=stderr,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,
            start_new_session=os.name!='nt')
    except BaseException:
        stdout.close();stderr.close();raise
    print('WORKER START',label,'device',slot['token'] or 'cpu','pid',process.pid,flush=True)
    return {'task':task,'root':child,'config':local,'slot':slot,'process':process,
            'stdout_handle':stdout,'stderr_handle':stderr,'stdout':str(stdout_path),'stderr':str(stderr_path)}

def validate_worker(worker):
    path=worker['root'];meta=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    state=json.loads((path/'status.json').read_text(encoding='utf-8'))
    if meta['state']!='passed' or state['state']!='passed':raise ValueError('Worker artifacts incomplete')
    if meta['code_hash']!=hash_obj(code_files()) or meta['config_hash']!=hash_obj(worker['config']):
        raise ValueError('Worker code/config differs from dispatched task')
    hashes=json.loads((path/'output_hashes.json').read_text(encoding='utf-8'))
    for name,digest in hashes.items():
        target=(path/name).resolve()
        if not target.is_relative_to(path.resolve()) or hash_file(target)!=digest:
            raise ValueError(f'Worker artifact changed: {name}')

def merge(root,c,workers):
    from .config import validate
    validate(c)
    wanted={(ds,v) for ds in c['datasets'] for v in c['cohort_variants'][ds]}
    actual=[tuple(w['task']) for w in workers]
    if len(actual)!=len(wanted) or set(actual)!=wanted:raise ValueError('Missing or duplicate cohort task')
    performance=[];explanation=[];ledger=[]
    for worker in workers:
        validate_worker(worker)
        ds,variant=worker['task'];old=worker['root']/ds;dest=root/ds;dest.mkdir(exist_ok=True)
        for src in old.iterdir():
            if src.name in c['cohort_variants'][ds] and src.name!=variant:continue
            files=[src] if src.is_file() else [p for p in src.rglob('*') if p.is_file()]
            for p in files:
                target=dest/p.relative_to(old)
                if target.exists():
                    if hash_file(target)!=hash_file(p):raise ValueError(f'Conflicting shared cohort artifact: {ds}/{p.relative_to(old)}')
                else:
                    target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
        for name,collector in [('all_performance_seeds.csv',performance),('all_explanation_seeds.csv',explanation)]:
            path=worker['root']/name
            if path.is_file():collector.append(pd.read_csv(path,float_precision='round_trip'))
        resources=json.loads((worker['root']/'resource_ledger.json').read_text(encoding='utf-8'))
        ledger.extend(resources['runs'])
    write_json(root/'worker_provenance.json',{'expected_tasks':sorted(wanted),
        'verified_tasks':[{'dataset':w['task'][0],'variant':w['task'][1],'run':str(w['root']),
            'manifest_sha256':hash_file(w['root']/'manifest.json'),'slot':w['slot']} for w in workers]})
    return performance,explanation,ledger

def run(config,stage='all',bundle=None,reuse_runs=(),allow_database=False,gpu_ids=None,cpu_workers=1):
    from .config import validate
    validate(config)
    if stage not in ('extract','split','train','all'):raise ValueError('Unsupported coordinated stage')
    short_id=datetime.now().astimezone().strftime('%Y-%m-%d_%H_%M_%S_%f')+'_g'
    root=new_run(config,'coordinated_'+stage,output=ROOT/'runs'/short_id);started=time.perf_counter()
    print('COORDINATED RUN',root,flush=True)
    active=[];finished=[];failed=[]
    try:
        atomic_status(root,state='running',phase='preparing_all_csv_inputs',pid=os.getpid())
        input_bundle=ensure(config,explicit=bundle or config.get('csv_bundle'),reuse_runs=reuse_runs,allow_database=allow_database)
        c=deepcopy(config);c.update(source='csv',csv_bundle=str(input_bundle))
        meta=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        meta.update(config=c,config_hash=hash_obj(c),source='csv',input_paths=[str(input_bundle)])
        write_json(root/'manifest.json',meta)
        write_json(root/'inputs_ready.json',{'state':'passed','datasets':c['datasets'],'csv_bundle':str(input_bundle),
          'bundle_manifest_sha256':hash_file(input_bundle/'bundle_manifest.json'),
          'policy':'every requested full audited SQL input ready before any worker starts'})
        if stage=='extract':
            atomic_status(root,state='passed',phase='all_csv_inputs_ready',csv_bundle=str(input_bundle))
            status(root,'passed',stage=stage,csv_bundle=str(input_bundle));freeze_outputs(root)
            print('CSV READY',input_bundle,flush=True);return root
        devices=slots(c,stage,gpu_ids,cpu_workers)
        pending=[(ds,v) for ds in c['datasets'] for v in c['cohort_variants'][ds]]
        if os.name=='nt':
            longest=ROOT/'runs'/(short_id.removesuffix('_g')+'_w0')/'mimiciii'/'all'/'s42'/'context'/'total_budget_10000'/'evaluation'/'xgb_distilled_cl_validation_calibrated_calibration_diagnostics.json'
            if len(str(longest).encode('utf-16-le'))//2>=260:
                raise ValueError('Windows output path exceeds file API limit; use a shorter project folder before starting workers')
        write_json(root/'execution_plan.json',{'expected_tasks':pending,'devices':devices,
          'policy':'one cohort per GPU at a time; all original seeds/settings retained; no automatic retry',
          'failure_policy':'continue other independent tasks; full completion blocked if any task fails'})
        while pending or active:
            used={w['slot']['token']+'_'+str(w['slot'].get('index','')) for w in active}
            for slot in devices:
                key=slot['token']+'_'+str(slot.get('index',''))
                if pending and key not in used:
                    active.append(spawn(root,c,pending.pop(0),slot,stage));used.add(key)
            for worker in list(active):
                code=worker['process'].poll()
                if code is None:continue
                active.remove(worker);worker['stdout_handle'].close();worker['stderr_handle'].close()
                try:
                    if code:raise RuntimeError(f'Process exit {code}; see {worker["stderr"]}')
                    validate_worker(worker)
                except Exception as exc:
                    failed.append({'task':worker['task'],'exit_code':code,'error':str(exc),
                      'stderr':worker['stderr'],'stopped_at':datetime.now().astimezone().isoformat()})
                    print('WORKER FAILED',worker['task'],str(exc),flush=True)
                else:
                    finished.append(worker);print('WORKER PASSED',worker['task'],flush=True)
            atomic_status(root,state='running_with_failures' if failed else 'running',phase='cohort_workers',
                completed=[w['task'] for w in finished],failed=failed,pending=pending,
                active=[{'task':w['task'],'pid':w['process'].pid,'device':w['slot'],'stdout':w['stdout'],'stderr':w['stderr']} for w in active])
            if active:time.sleep(1)
        if failed:raise RuntimeError(f'{len(failed)} cohort tasks failed; see coordination_status.json and worker_logs')
        atomic_status(root,state='running',phase='merging_and_consistency_check',completed=[w['task'] for w in finished])
        performance,explanation,ledger=merge(root,c,finished)
        from run_revision import complete_outputs
        complete_outputs(root,c,stage,performance,explanation,ledger,started,c['datasets'],
                         final_state='analysis_complete' if stage=='all' else 'passed')
        independent_report=None
        if stage=='all':
            atomic_status(root,state='running',phase='independent_validation',completed=[w['task'] for w in finished])
            # Refresh output hashes after updating the live coordinator state.
            freeze_outputs(root)
            from independent_verify import verify
            independent_report=verify(root)
        atomic_status(root,state='passed',phase='complete',completed=[w['task'] for w in finished],
                      independent_report=str(independent_report) if independent_report else None)
        status(root,'passed',stage=stage,completed_datasets=c['datasets'],independent_validation=stage=='all')
        freeze_outputs(root);print('COORDINATED PASSED',root,flush=True);return root
    except BaseException as exc:
        # Fatal dispatch errors or user interruption stop only owned child processes.
        # A scientific worker failure is collected above; other tasks still finish.
        for worker in active:
            if worker['process'].poll() is None:worker['process'].terminate()
        for worker in active:
            try:worker['process'].wait(timeout=10)
            except subprocess.TimeoutExpired:worker['process'].kill();worker['process'].wait()
            worker['stdout_handle'].close();worker['stderr_handle'].close()
        (root/'traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
        atomic_status(root,state='failed',phase='stopped',error=str(exc),failed_tasks=failed,
                      completed=[w['task'] for w in finished])
        status(root,'failed',stage=stage,error_type=type(exc).__name__,message=str(exc));raise
