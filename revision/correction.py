"""Validated, provenance-preserving import into the unified DAG; never modifies source."""
from pathlib import Path
from copy import deepcopy
from datetime import datetime
import json
from .io import ROOT,hash_file,hash_obj,code_files,write_json
from .task_store import Store,atomic_json,lock
from .experiment_plan import plan

APPROVED={'028533343f8fe6fc280fa66b5e8f337e2b443e238325fd4be150ac492fb70a80','fe1d02a57e25a33612bf1e2683ad3bf749ee988ebd5d19b3b9e0dd74c63c88ee','b8eed198c7a28cd2f9e39dc41054d0ced06d76c8d1e0d0c07ffa365e2238e236','ec9799c8e1eac440719faf9bf15db1475a3024f11f947f2aae10644a56741c3c','f037d2598ce114320393f6768936c4f74c1981e94268c331468e63407c9c699c',
          'b673dafff0e145e0d2fc0cd29ed494fe9c6b8799e5e8b44593896effc979219f'}

def normalized(params):
    x=deepcopy(params)
    if 'training' in x and any(k.startswith('teacher_') for k in x['training']):
        x['training'].setdefault('teacher_precision','float32')
    return x

def source_audit(source):
    source=Path(source).resolve();m=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    g=json.loads((source/'plan.json').read_text(encoding='utf-8'))
    if m['state']!='completed':raise ValueError('Only a completed source run is importable')
    if hash_obj(m['code_files'])!=m['code_hash']:raise ValueError('Source code certificate mismatch')
    if m['code_hash'] not in APPROVED:raise ValueError('Source code version has not been scientifically approved for import')
    code_root=source.parent.parent
    for name,digest in m['code_files'].items():
        path=(code_root/name).resolve()
        if not path.is_relative_to(code_root) or hash_file(path)!=digest:raise ValueError('Source code changed: '+name)
    if m.get('correction'):
        upstream=Path(m['correction']['source_run'])
        if hash_file(upstream/'manifest.json')!=m['correction']['source_manifest_hash'] or hash_file(upstream/'plan.json')!=m['correction']['source_plan_hash']:raise ValueError('Upstream provenance changed')
        source_audit(upstream)
    c=deepcopy(m['config'])
    if c['training'].get('teacher_precision','float32')!='float32':raise ValueError('FP32 correction cannot import autocast')
    if c['source']!='csv':raise ValueError('Official correction requires clinical CSV input')
    from .inputs import ensure
    bundle=ensure(c,explicit=c['csv_bundle'],allow_database=False)
    if hash_file(bundle/'bundle_manifest.json')!=m['input_hash']:raise ValueError('Source input certificate changed')
    if hash_file(ROOT/'checkpoints'/'tabpfn-v2-classifier.ckpt')!=m['environment_signature']['checkpoint_hash']:raise ValueError('Pretrained TabPFN weight differs from source')
    store=Store(source/'checkpoints')
    for name,node in g['nodes'].items():
        if not store.valid(node['key']):raise ValueError('Source task incomplete: '+name)
        if hash_obj(node['spec'])!=node['key']:raise ValueError('Source graph key mismatch: '+name)
        if (store.directory(node['key'])/'reference.json').exists():
            if not m.get('correction') or name not in m['correction']['imported']:raise ValueError('Undocumented imported node')
        else:
            cert=json.loads((store.directory(node['key'])/'complete.json').read_text(encoding='utf-8'))
            if cert['spec']!=node['spec']:raise ValueError('Source graph/checkpoint mismatch: '+name)
    return m,g,c,store

def reference(store,key,source_store,oldkey):
    p=store.directory(key);p.mkdir(exist_ok=True)
    certfile='reference.json' if (source_store.directory(oldkey)/'reference.json').exists() else 'complete.json'
    value={'certificate_file':certfile,'target_key':key,'source_store':str(source_store.root.resolve()),'source_key':oldkey,
           'complete_hash':hash_file(source_store.directory(oldkey)/certfile),
           'policy':'immutable original computation; not computed by corrected code'}
    path=p/'reference.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=value:raise ValueError('Import reference changed')
    else:atomic_json(path,value)
    if not store.valid(key):raise ValueError('Invalid imported reference')

def correct(source,cpu_workers=2):
    from .experiment_runner import resolve_run,run,finish
    source=Path(source).resolve()
    active=ROOT/'active_correction.json'
    active_value={'source_run':str(source),'precision':'float32'}
    if active.exists():
        if json.loads(active.read_text(encoding='utf-8'))!=active_value:raise ValueError('Active correction source differs')
    else:atomic_json(active,active_value)
    print('VALIDATING SOURCE',source,flush=True)
    m,old,c,ss=source_audit(source)
    c['training']['teacher_precision']='float32'
    c['execution']['cpu_workers']=cpu_workers
    # Scientific configuration is inherited, not replaced by current defaults.
    code=hash_obj(code_files());g=plan(c,code,m['input_hash'])
    expected_packages=m['environment_signature']['packages']
    import importlib.metadata
    if any(importlib.metadata.version(k)!=v for k,v in expected_packages.items()):raise ValueError('Correction environment differs from source')
    root=resolve_run(c,m['input_hash']);store=Store(root/'checkpoints')
    correction={'source_run':str(source),'source_code_hash':m['code_hash'],
                'source_manifest_hash':hash_file(source/'manifest.json'),'source_plan_hash':hash_file(source/'plan.json'),
                'original_source_code_hash':m.get('correction',{}).get('original_source_code_hash',m.get('correction',{}).get('source_code_hash',m['code_hash'])),
                'precision':'float32','analysis_sources':{},'imported':[],'recomputed':[],'synthesized_shards':[]}
    # Map logical jobs by scientific parameters and named dependencies, never by file existence.
    with lock(root/'import.lock.json'):
        for name,node in g['nodes'].items():
            original=old['nodes'].get(name)
            if node['kind']=='shap_shard' and original is None:
                continue
            if original is None:raise ValueError('Unapproved new scientific job: '+name)
            nd=[n for n in node['deps'] if g['nodes'][n]['kind']!='shap_shard']
            od=[n for n in original['deps'] if old['nodes'][n]['kind']!='shap_shard']
            if node['kind']!=original['kind'] or normalized(node['params'])!=normalized(original['params']) or nd!=od:
                raise ValueError('Scientific conditions changed: '+name)
            changed=node['kind']=='shap' and node['params']['model_id'] in ['xgboost_cl','xgboost_fl'] and node['params']['bg']>100
            if changed and m.get('correction'):
                # Already corrected outputs are reusable only with actual masker count/hash evidence.
                import numpy as np
                from .shap_runner import patient_sample
                from .io import hash_frame
                result=ss.load(original['key']);pr=ss.load(old['nodes'][original['deps'][1]]['key']);a=pr['aligned'];p=node['params']
                bg=patient_sample(a[a.partition.eq('private')],p['bg'],p['seed']);bx=pr['xt'].loc[bg.index]
                full_hash=hash_obj(bx.to_numpy(dtype=np.float32))
                if len(result['row_keys'])!=p['n'] or result['background_hash']!=hash_frame(bx):raise ValueError('Corrected background lineage mismatch')
                changed=not all(ss.load(k)['metadata'].get('effective_background_rows')==p['bg'] and ss.load(k)['metadata'].get('effective_background_hash')==full_hash for k in result['row_keys'])
            if node['kind']=='analysis':
                changed=any(s in correction['recomputed'] for s in node['params']['shap'].values())
                if changed:correction['analysis_sources'][name]={'store':str(ss.root),'key':original['key']}
            if changed:correction['recomputed'].append(name)
            else:
                reference(store,node['key'],ss,original['key']);correction['imported'].append(name)
                if node['kind']=='shap' and node['params']['model_id'] in ['xgboost_cl','xgboost_fl'] and node['params']['bg']>100:
                    for rowkey in ss.load(original['key'])['row_keys']:reference(store,rowkey,ss,rowkey)
        # Parallel shards are bookkeeping over an already completed exact aggregate.
        for name,node in g['nodes'].items():
            if node['kind']!='shap_shard' or name in old['nodes']:continue
            aggregate=name.rsplit('/patients_',1)[0];original=old['nodes'][aggregate]
            result=ss.load(original['key']);p=node['params'];start,stop=p['start'],p['stop']
            keys=result['row_keys'][start:stop]
            for key in keys:
                if not ss.valid(key):raise ValueError('Source per-patient SHAP checkpoint missing')
            store.get(node['spec'],lambda out:{'row_keys':keys,'start':start,'stop':stop,
                'patient_ids':result['patients'].iloc[start:stop].patient_id.astype(str).tolist(),
                'imported_aggregate_key':original['key'],'scientific_computation':False})
            correction['synthesized_shards'].append(name)
        atomic_json(root/'plan.json',g)
        target=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        if 'correction' in target and target['correction']!=correction:raise ValueError('Correction lineage changed')
        target['correction']=correction;atomic_json(root/'manifest.json',target)
        atomic_json(root/'import_audit.json',correction)
    print('IMPORTED',len(correction['imported']),'RECOMPUTE',correction['recomputed'],flush=True)
    run(root,g,cpu_workers=cpu_workers)
    # Verification/export can resume independently after completed scientific work.
    from .finalize import finalize
    finalize(root)
    if hash_file(source/'manifest.json')!=correction['source_manifest_hash'] or hash_file(source/'plan.json')!=correction['source_plan_hash']:
        raise ValueError('Source provenance changed during correction')
    print('CORRECTION VERIFIED',root,flush=True)
    return root
