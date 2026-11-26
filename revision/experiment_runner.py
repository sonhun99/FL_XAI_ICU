"""Single-owner resumable DAG dispatcher; global base gate; GPU/model-level work."""
from pathlib import Path
from datetime import datetime
import json,os,sys,socket,subprocess,time,traceback
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from copy import deepcopy
from .io import ROOT,code_files,hash_obj,hash_file,runtime,write_json,save_frame
from .task_store import Store,atomic_json,lock
from .experiment_plan import plan

def discover(c):
    if c['teacher_backend']=='fixture_logistic' or c['training']['teacher_device']=='cpu':return []
    import torch
    count=torch.cuda.device_count();visible=os.environ.get('CUDA_VISIBLE_DEVICES');tokens=visible.split(',') if visible else [str(i) for i in range(count)]
    devices=[]
    minimum=20*1024**3 if c['purpose']=='research' else 1024**3
    for i in range(count):
        with torch.cuda.device(i):free,total=torch.cuda.mem_get_info()
        if free>=minimum:devices.append({'token':tokens[i].strip(),'index':i,'free':free,'total':total,'name':torch.cuda.get_device_properties(i).name})
    if not devices:raise ValueError('사용 가능한 NVIDIA CUDA GPU 또는 검증된 메모리 여유가 없습니다. 실험 조건은 자동 축소하지 않습니다.')
    return devices

def resolve_run(c,input_hash,new=False,resume=None):
    import importlib.metadata
    packages={name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','scikit-learn','xgboost','lightgbm','shap','torch','tabpfn']}
    checkpoint=ROOT/'checkpoints'/'tabpfn-v2-classifier.ckpt'
    environment={'packages':packages,'checkpoint_hash':hash_file(checkpoint) if c['teacher_backend']=='tabpfn' else None}
    code=hash_obj(code_files());science=deepcopy(c);science.get('execution',{}).pop('cpu_workers',None)
    identity=hash_obj({'config':science,'input':input_hash,'code':code,'environment':environment});parent=ROOT/'experiments';parent.mkdir(exist_ok=True)
    if resume:
        root=(parent/resume).resolve() if not Path(resume).is_absolute() else Path(resume).resolve()
        if not root.is_relative_to(parent.resolve()):raise ValueError('Resume path outside experiments')
        m=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        if m['identity']!=identity:raise ValueError('재개 설정/data/code가 원래 실행과 다릅니다. 새 실행이 필요합니다.')
        return root
    candidates=[]
    if not new:
        for p in parent.glob('*/manifest.json'):
            m=json.loads(p.read_text(encoding='utf-8'))
            if m['identity']==identity:candidates.append(p.parent)
        incomplete=[p for p in candidates if json.loads((p/'manifest.json').read_text(encoding='utf-8'))['state']!='completed']
        if len(incomplete)>1:raise ValueError(f'재개 후보가 여러 개입니다. --resume으로 선택: {[p.name for p in incomplete]}')
        if incomplete:return incomplete[0]
        if candidates:return sorted(candidates)[-1]
    root=parent/(datetime.now().astimezone().strftime('%Y-%m-%d_%H_%M_%S_%f')+'_e');root.mkdir()
    atomic_json(root/'manifest.json',{'identity':identity,'config':c,'input_hash':input_hash,'code_hash':code,'code_files':code_files(),
        'runtime':runtime(),'environment_signature':environment,'state':'pending','run_id':root.name,'created':datetime.now().astimezone().isoformat()})
    return root

def worker(root,name):
    root=Path(root);g=json.loads((root/'plan.json').read_text(encoding='utf-8'));m=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    node=g['nodes'][name];store=Store(root/'checkpoints');c=m['config'];c=deepcopy(c)
    if m.get('correction'):c['_correction']=m['correction']
    if m.get('additional_import'):c['_additional_import']=m['additional_import']
    if m.get('budget_correction'):c['_budget_correction']=m['budget_correction']
    if node['gpu']:c['training']['teacher_device']='cuda:0'
    from .experiment_tasks import perform
    dep=[store.load(g['nodes'][n]['key']) for n in node['deps']]
    store.get(node['spec'],lambda out:perform(node,dep,c,store,out))
    print('TASK COMPLETED',name,flush=True)

def initialize_worker(device,threads,parent_pid):
    os.environ.update(PYTHONUTF8='1',PYTHONUNBUFFERED='1',MPLBACKEND='Agg',CUDA_VISIBLE_DEVICES=device or '',
                      OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads))
    # A forced parent kill must not leave GPU pool children running indefinitely.
    import threading
    from .task_store import alive
    def parent_watch():
        while True:
            time.sleep(1)
            if not alive(parent_pid):os._exit(1)
    threading.Thread(target=parent_watch,daemon=True).start()

def pool_job(root,name,log_path):
    from contextlib import redirect_stdout,redirect_stderr
    with open(log_path,'x',encoding='utf-8',buffering=1) as f,redirect_stdout(f),redirect_stderr(f):
        try:worker(root,name)
        except BaseException:
            traceback.print_exc();raise
        finally:
            import gc;gc.collect()
            if 'torch' in sys.modules:sys.modules['torch'].cuda.empty_cache()
    return True

def verify_base(g,store):
    for name in g['base_gate']:
        result=store.load(g['nodes'][name]['key'])
        if len(result['performance'])!=14 or len(result['explanation'])!=4:raise ValueError('기본 모델/평가 결과 누락')
        for mid,n in result['references']['shap'].items():
            s=store.load(g['nodes'][n]['key'])
            if len(s['patients'])!=g['nodes'][n]['params']['n'] or not __import__('numpy').isfinite(s['values']).all():raise ValueError(f'기본 SHAP 누락: {mid}')

def finish(root,g,store,selected):
    performance=[];explanation=[];verification=[]
    names=[n for n in g['scenarios'] if n in selected]
    for name in names:
        r=store.load(g['nodes'][name]['key']);performance.append(r['performance']);explanation.append(r['explanation'])
        for mid,sname in r['references']['shap'].items():
            s=store.load(g['nodes'][sname]['key']);np=__import__('numpy')
            if np.max(np.abs(s['residual']))>g['nodes'][sname]['params']['tolerance']:raise ValueError('SHAP residual')
            verification.append({'scenario':name,'model':mid,'rows':len(s['patients']),'maximum_residual':float(np.max(np.abs(s['residual']))),'row_keys':s['row_keys']})
    import pandas as pd
    dest=root/('summary_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));dest.mkdir()
    pp=pd.concat(performance,ignore_index=True);ee=pd.concat(explanation,ignore_index=True)
    save_frame(dest/'performance.csv',pp);save_frame(dest/'explanation.csv',ee)
    # Scenario differences are descriptive; never pair different seed splits by row position.
    diffs=[]
    for table,group,kind in [(pp,['dataset','model','probability'],'performance'),(ee,['dataset','cl','fl','comparison'],'explanation')]:
        for keys,rows in table.groupby(group):
            base=rows[rows.scenario.eq('base')]
            if len(base)!=1:raise ValueError('Missing unique baseline')
            for _,row in rows[~rows.scenario.eq('base')].iterrows():
                for metric in table.select_dtypes('number').columns:
                    diffs.append({**dict(zip(group,keys if isinstance(keys,tuple) else (keys,))),'scenario':row.scenario,'analysis':kind,'metric':metric,
                                  'base':base.iloc[0][metric],'side':row[metric],'difference':row[metric]-base.iloc[0][metric],
                                  'interpretation':'descriptive condition difference, not a paired cross-seed test'})
    save_frame(dest/'side_minus_base.csv',pd.DataFrame(diffs))
    atomic_json(dest/'verification.json',{'state':'passed','scenarios':names,'shap':verification,'all_task_outputs_hash_verified':True})
    return dest

def run(root,g,stage='all',cpu_workers=2,selected_sides=None):
    store=Store(root/'checkpoints');m=json.loads((root/'manifest.json').read_text(encoding='utf-8'));c=m['config']
    if stage=='base':wanted={n for n,v in g['nodes'].items() if v['phase']=='base'}
    elif selected_sides:
        wanted={n for n,v in g['nodes'].items() if v['phase']=='base'}
        prefixes={'seed':'seed_','order':'order_','context':'context_','background':'background_','patients':'patients_','shap_seed':'shap_seed_'}
        wanted.update(n for n in g['nodes'] if any(n.split('/')[1].startswith(prefixes[s]) for s in selected_sides))
    else:wanted=set(g['nodes'])
    if all(store.valid(g['nodes'][n]['key']) for n in wanted):
        if m['state']!='completed':
            with lock(root/'execution.lock.json'):
                verify_base(g,store);summary=finish(root,g,store,wanted)
                m['state']='completed' if len(wanted)==len(g['nodes']) else 'base_completed' if stage=='base' else 'partial_completed'
                m['summary']=str(summary);atomic_json(root/'manifest.json',m)
                atomic_json(root/'status.json',{'state':m['state'],'base_complete':True,'summary':str(summary),'tasks':{n:'completed' for n in wanted}})
        print('REQUEST ALREADY COMPLETED',root,flush=True);return
    with lock(root/'execution.lock.json'):
        devices=discover(c);active={};failed=[];finished=set();logs=root/'logs';logs.mkdir(exist_ok=True)
        context=multiprocessing.get_context('spawn');threads=c['training']['threads']
        cpu_workers=min(cpu_workers,max(1,(os.cpu_count() or 1)//threads))
        pools={None:ProcessPoolExecutor(max_workers=cpu_workers,mp_context=context,initializer=initialize_worker,initargs=(None,threads,os.getpid()))}
        for d in devices:pools[d['token']]=ProcessPoolExecutor(max_workers=1,mp_context=context,initializer=initialize_worker,initargs=(d['token'],threads,os.getpid()))
        gate_verified=False
        try:
            while True:
                finished={n for n in wanted if store.valid(g['nodes'][n]['key'])}
                gate=all(n in finished for n in g['base_gate'])
                if gate and not gate_verified:verify_base(g,store);gate_verified=True
                ready=[n for n in wanted if n not in finished and n not in active and all(d in finished for d in g['nodes'][n]['deps']) and (g['nodes'][n]['phase']=='base' or gate)]
                ready.sort(key=lambda n:(g['nodes'][n]['phase']!='base',g['nodes'][n]['kind']=='analysis',n))
                used={a['device'] for a in active.values() if a['device'] is not None};cpu=sum(a['device'] is None for a in active.values())
                for name in ready:
                    node=g['nodes'][name];device=None
                    if node['gpu']:
                        available=[d for d in devices if d['token'] not in used]
                        if not available:continue
                        import torch
                        memory_limit=20*1024**3 if c['purpose']=='research' else 1024**3
                        usable=[]
                        for candidate in available:
                            with torch.cuda.device(candidate['index']):free,total=torch.cuda.mem_get_info()
                            if free>=memory_limit:usable.append(candidate)
                        if not usable:
                            if not active:raise MemoryError('선택 GPU의 가용 메모리가 실행 조건보다 부족합니다. 조건 축소 없이 checkpoint에서 대기/재개하십시오.')
                            continue
                        available=usable
                        if c['purpose']=='research':
                            import psutil
                            if psutil.virtual_memory().available<12*1024**3:
                                if not active:raise MemoryError('새 teacher 작업을 위한 host RAM 여유가 부족합니다. 조건 자동 축소 없음.')
                                continue
                        device=available[0]['token'];used.add(device)
                    else:
                        if cpu>=cpu_workers:continue
                        cpu+=1
                    path=logs/(node['key'][:20]+'_'+datetime.now().strftime('%y%m%d%H%M%S%f')+'.log')
                    future=pools[device].submit(pool_job,str(root),name,str(path))
                    active[name]={'future':future,'device':device,'log':str(path)}
                    print('START',name,'GPU '+device if device is not None else 'CPU',flush=True)
                for name,a in list(active.items()):
                    if not a['future'].done():continue
                    del active[name]
                    try:a['future'].result();code=0
                    except BaseException as exc:code=str(exc)
                    if code or not store.valid(g['nodes'][name]['key']):failed.append({'task':name,'error':code,'log':a['log']})
                    else:print('COMPLETE',name,flush=True)
                states={n:('completed' if n in finished else 'running' if n in active else 'pending') for n in wanted}
                atomic_json(root/'status.json',{'state':'running','pid':os.getpid(),'base_complete':gate,'tasks':states,
                    'active':{n:{'device':a['device'],'log':a['log']} for n,a in active.items()},'devices':devices,'failed':failed})
                if failed:raise RuntimeError(f'작업 실패. 재개 시 완료 checkpoint 유지: {failed}')
                if len(finished)==len(wanted) and not active:break
                if not active and not ready:
                    if any(n not in finished and store.valid(g['nodes'][n]['key']) for n in wanted):continue
                    raise RuntimeError('Unresolved task dependencies')
                time.sleep(.2)
            summary=finish(root,g,store,wanted)
            m['state']='completed' if len(wanted)==len(g['nodes']) else 'base_completed' if stage=='base' else 'partial_completed';m['summary']=str(summary);atomic_json(root/'manifest.json',m)
            atomic_json(root/'status.json',{'state':m['state'],'base_complete':True,'summary':str(summary),'tasks':{n:'completed' for n in wanted}})
            print('PASSED',root,'SUMMARY',summary,flush=True)
        except BaseException as exc:
            # Stop only children owned by this invocation; their committed checkpoints survive.
            for pool in pools.values():
                for process in (getattr(pool,'_processes',{}) or {}).values():
                    if process.is_alive():process.terminate()
            state='stopped' if isinstance(exc,KeyboardInterrupt) else 'failed';m['state']=state;atomic_json(root/'manifest.json',m)
            atomic_json(root/'status.json',{'state':state,'error':str(exc),'traceback':traceback.format_exc(),'failed':failed,'checkpoint_policy':'committed work retained'})
            raise
        finally:
            for pool in pools.values():pool.shutdown(wait=True,cancel_futures=True)
