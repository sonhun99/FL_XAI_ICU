"""Audited additional experiment execution; source artifacts remain immutable."""
from pathlib import Path
from copy import deepcopy
import json
from .io import ROOT,hash_obj,hash_file,code_files
from .task_store import Store,atomic_json,lock
from .correction import source_audit,reference,normalized
from .experiment_plan import plan

PROTOCOL={'context_seeds':[43,44],'kernel_budgets':[],'high_risk_max_patients':300,'high_risk_selection_seed':171,
          'new_training_seeds':[46,47],'new_orders':['2341','3412','4123'],
          'reporting':'All original and additional outcomes retained; no outcome-dependent further expansion or automatic replacement.'}

def import_existing(root,g,m,old,ss):
    store=Store(root/'checkpoints');info={'source_run':str(ss.root.parent),'source_manifest_hash':hash_file(ss.root.parent/'manifest.json'),
        'source_plan_hash':hash_file(ss.root.parent/'plan.json'),'imported':[],'new_tasks':[],'patient_sources':{}}
    for name,node in g['nodes'].items():
        original=old['nodes'].get(name)
        if original is None:info['new_tasks'].append(name);continue
        if node['kind']!=original['kind'] or normalized(node['params'])!=normalized(original['params']) or node['deps']!=original['deps']:
            raise ValueError('Existing scientific job changed: '+name)
        if any(d not in info['imported'] for d in node['deps']):raise ValueError('Imported job has changed dependency: '+name)
        reference(store,node['key'],ss,original['key']);info['imported'].append(name)
        if node['kind']=='shap':
            # Imported aggregate contains references to committed per-patient jobs.
            from .extended_checks import owner
            physical,physical_key=owner(ss,original['key'])
            for key in physical.load(physical_key)['row_keys']:reference(store,key,physical,key)
    for ds in m['config']['datasets']:
        a=old['nodes'][f'{ds}/base/analysis']['params']
        for mid in a['models']:
            name=f'{ds}/patients_300/shap/{mid}'
            if name not in old['nodes']:name=a['shap'][mid]
            n=old['nodes'][name];p=n['params']
            from .extended_checks import owner
            physical,physical_key=owner(ss,n['key'])
            info['patient_sources'][ds+'/'+mid]={'store':str(physical.root),'key':physical_key,'model':a['models'][mid],'prep':a['prep'],
                'bg':p['bg'],'seed':p['seed'],'kernel_nsamples':p['kernel_nsamples'],'tolerance':p['tolerance']}
    target=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if target.get('additional_import') and target['additional_import']!=info:raise ValueError('Additional provenance changed')
    target['additional_import']=info
    # Legacy precision and certified identical central teacher restoration are inherited explicitly.
    target['correction']={'source_run':info['source_run'],'source_manifest_hash':info['source_manifest_hash'],'source_plan_hash':info['source_plan_hash'],
        'source_code_hash':m['code_hash'],'original_source_code_hash':m.get('correction',{}).get('original_source_code_hash',m['code_hash']),
        'imported':info['imported'],'recomputed':info['new_tasks'],'analysis_sources':{}}
    atomic_json(root/'manifest.json',target);atomic_json(root/'additional_import_audit.json',info)
    return info

def execute(source,cpu_workers=2):
    source=Path(source).resolve();active=ROOT/'active_additional.json';value={'source_run':str(source),'protocol':PROTOCOL,'precision':'float32'}
    if active.exists() and json.loads(active.read_text(encoding='utf-8'))!=value:raise ValueError('Active additional source/protocol differs')
    if not active.exists():atomic_json(active,value)
    print('ADDITIONAL SOURCE AUDIT START',source,flush=True)
    m,old,c,ss=source_audit(source)
    # Require full source's publication certificate, not merely a completed manifest.
    z=json.loads((source/'finalization.json').read_text(encoding='utf-8'))
    if z['state']!='passed' or z['run_identity']!=m['identity'] or z['code_hash']!=m['code_hash']:raise ValueError('Unverified source')
    for name,digest in z['outputs'].items():
        path=(source/name).resolve()
        if not path.is_relative_to(source) or hash_file(path)!=digest:raise ValueError('Source publication changed')
    import importlib.metadata
    if any(importlib.metadata.version(k)!=v for k,v in m['environment_signature']['packages'].items()):raise ValueError('Source package versions differ')
    c['training']['teacher_precision']='float32';c['training']['seeds']=[42,43,44,46,47]
    c['order']['orders']=['1234','4321','2413','2341','3412','4123']
    c['additional_experiments']=deepcopy(PROTOCOL);c['execution']['cpu_workers']=cpu_workers
    from .config import validate
    validate(c)
    from .experiment_runner import resolve_run,run
    root=resolve_run(c,m['input_hash']);g=plan(c,hash_obj(code_files()),m['input_hash'])
    with lock(root/'additional_import.lock.json'):
        path=root/'plan.json'
        if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=g:raise ValueError('Additional plan changed')
        if not path.exists():atomic_json(path,g)
        info=import_existing(root,g,m,old,ss)
    from .partial_reuse import import_partial
    import_partial(root,g)
    print('ADDITIONAL EXPERIMENT',root,'IMPORTED',len(info['imported']),'NEW',len(info['new_tasks']),flush=True)
    run(root,g,cpu_workers=cpu_workers)
    from .finalize import finalize
    finalize(root)
    if hash_file(source/'manifest.json')!=info['source_manifest_hash'] or hash_file(source/'plan.json')!=info['source_plan_hash']:raise ValueError('Source changed during additional run')
    print('ADDITIONAL VERIFIED',root,flush=True);return root
