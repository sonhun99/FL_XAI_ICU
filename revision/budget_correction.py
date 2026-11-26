"""Audited central-10000/local-2500 correction with semantic artifact reuse."""
from pathlib import Path
from copy import deepcopy
from collections import defaultdict
import json
from .io import ROOT,hash_obj,hash_file,code_files,hash_frame,write_json
from .task_store import Store,atomic_json,lock
from .correction import reference
from .extended_checks import owner

SOURCE_CODE='d75dd3653a493127aea63c0803cbdda2c5addb202156500577e983b01a64eef7'
MODIFIED={'run_experiment.py','revision/experiment_plan.py','revision/experiment_runner.py',
          'revision/experiment_tasks.py','revision/additional_tasks.py','revision/finalize.py'}
PROTOCOL={'central_cap':10000,'local_cap':2500,'seeds':[42,46,47],
          'orders':['1234','4321','2413'],'comparison_local_cap':10000,
          'precision':'float32','high_risk_max_patients':300,'high_risk_selection_seed':171,
          'reporting':'Preserve every original outcome. This is a new local-cap protocol; excluded seeds/orders remain archived, not falsely described as unperformed.'}

def signatures(g):
    result={};visiting=set()
    def sig(name):
        if name in result:return result[name]
        if name in visiting:raise ValueError('Cyclic scientific dependency')
        visiting.add(name);node=g['nodes'][name];p=deepcopy(node['params'])
        if node['kind']=='teacher' and p.get('evaluation') is None:p.pop('evaluation',None)
        def canonical(x):
            if isinstance(x,dict):return {k:canonical(v) for k,v in x.items()}
            if isinstance(x,list):return [canonical(v) for v in x]
            if isinstance(x,str) and x in g['nodes']:return {'scientific_job':sig(x)}
            return x
        value=hash_obj({'kind':node['kind'],'params':canonical(p),'deps':[sig(d) for d in node['deps']]})
        visiting.remove(name);result[name]=value;return value
    for name in g['nodes']:sig(name)
    return result

def audit_source(source):
    source=Path(source).resolve();m=json.loads((source/'manifest.json').read_text());g=json.loads((source/'plan.json').read_text())
    z=json.loads((source/'finalization.json').read_text())
    if m['state']!='completed' or m['code_hash']!=SOURCE_CODE or z['state']!='passed' or z['code_hash']!=m['code_hash'] or z['run_identity']!=m['identity']:raise ValueError('Unapproved/incomplete budget source')
    if hash_obj(m['code_files'])!=m['code_hash']:raise ValueError('Source code certificate')
    for name,digest in m['code_files'].items():
        path=(source.parent.parent/name).resolve()
        if not path.is_relative_to(source.parent.parent) or hash_file(path)!=digest:raise ValueError('Source code changed: '+name)
        if name not in MODIFIED and hash_file(ROOT/name)!=digest:raise ValueError('Unreviewed computational code change: '+name)
    for name,digest in z['outputs'].items():
        path=(source/name).resolve()
        if not path.is_relative_to(source) or hash_file(path)!=digest:raise ValueError('Source output changed: '+name)
    if m['config']['training']['teacher_precision']!='float32' or m['config']['source']!='csv':raise ValueError('Expected clinical FP32 CSV source')
    import importlib.metadata
    for name,version in m['environment_signature']['packages'].items():
        if importlib.metadata.version(name)!=version:raise ValueError('Package version changed: '+name)
    if hash_file(ROOT/'checkpoints/tabpfn-v2-classifier.ckpt')!=m['environment_signature']['checkpoint_hash']:raise ValueError('TabPFN weights changed')
    from .inputs import ensure
    bundle=ensure(m['config'],explicit=m['config']['csv_bundle'],allow_database=False)
    if hash_file(bundle/'bundle_manifest.json')!=m['input_hash']:raise ValueError('CSV input changed')
    ss=Store(source/'checkpoints')
    documented=set(m.get('correction',{}).get('imported',[]))|set(m.get('partial_reuse',{}).get('imported',[]))
    for name,node in g['nodes'].items():
        if hash_obj(node['spec'])!=node['key'] or not ss.valid(node['key']):raise ValueError('Invalid source node: '+name)
        if (ss.directory(node['key'])/'reference.json').exists() and name not in documented:raise ValueError('Undocumented source reuse: '+name)
        physical,key=owner(ss,node['key']);cert=json.loads((physical.directory(key)/'complete.json').read_text())
        if key==node['key'] and cert['spec']!=node['spec']:raise ValueError('Source checkpoint specification mismatch')
    print('BUDGET SOURCE VERIFIED',source,flush=True)
    return m,g,ss

def configuration(m,cpu_workers):
    c=deepcopy(m['config']);c['training'].update(seeds=PROTOCOL['seeds'],teacher_precision='float32',teacher_local_context_cap=2500)
    c['order']['orders']=PROTOCOL['orders'];c['context_comparison_local_cap']=10000;c['execution']['cpu_workers']=cpu_workers
    c['additional_experiments']={'context_seeds':[],'kernel_budgets':[],'high_risk_max_patients':300,'high_risk_selection_seed':171,
        'new_training_seeds':[],'new_orders':[],'reporting':PROTOCOL['reporting']}
    c['budget_protocol']=deepcopy(PROTOCOL)
    from .config import validate
    validate(c)
    return c

def source_analysis_name(name):
    return name.replace('/context_local_10000/','/base/')

def install_references(root,g,m,old,ss):
    ns=signatures(g);os=signatures(old);index=defaultdict(list)
    for name,node in old['nodes'].items():
        if node['kind'] not in ['analysis','risk_analysis']:index[os[name]].append(name)
    store=Store(root/'checkpoints');mapping={};new=[];analyses={}
    for name,node in g['nodes'].items():
        candidates=index.get(ns[name],[]) if node['kind'] not in ['analysis','risk_analysis'] else []
        if candidates:
            original=name if name in candidates else sorted(candidates)[0];oldnode=old['nodes'][original]
            reference(store,node['key'],ss,oldnode['key']);mapping[name]=original
            physical,key=owner(ss,oldnode['key']);value=physical.load(key)
            if isinstance(value,dict):
                for rowkey in value.get('row_keys',[]):
                    if not store.valid(rowkey):
                        row_store=ss if ss.valid(rowkey) else physical
                        if not row_store.valid(rowkey):raise ValueError('Source patient checkpoint missing: '+rowkey)
                        reference(store,rowkey,row_store,rowkey)
        else:new.append(name)
        if node['kind']=='analysis':
            original=source_analysis_name(name)
            if original not in old['nodes']:raise ValueError('Missing statistical source: '+original)
            op=old['nodes'][original]['params'];p=node['params']
            if p['statistics']!=op['statistics'] or p['explanation_metrics']!=op['explanation_metrics'] or ns[p['prep']]!=os[op['prep']]:raise ValueError('Statistical definition/split changed')
            analyses[name]={'store':str(ss.root),'key':old['nodes'][original]['key'],'source_name':original,
                'prediction_equal':{mid:ns[n]==os[op['pred'][mid]] for mid,n in p['pred'].items()},
                'shap_equal':{mid:ns[n]==os[op['shap'][mid]] for mid,n in p['shap'].items()}}
    # Fail closed rather than accidentally launching a second multi-day central run.
    for name,node in g['nodes'].items():
        kind=node['kind'];p=node['params']
        protected=(kind in ['cohort','prepare','tree'] or (kind=='teacher' and p['index']==0)
            or (kind=='student' and p['model_id']!='xgb_feddf_fl')
            or (kind=='predict' and g['nodes'][node['deps'][0]]['params'].get('model_id')!='xgb_feddf_fl')
            or (kind in ['shap','shap_shard'] and p['model_id']!='xgb_feddf_fl'))
        if protected and name not in mapping:raise ValueError('Unchanged expensive job could not be safely imported: '+name)
    # Per-patient SHAP may be shared across aggregate sizes and high-risk pairs.
    # The scientific model/preprocessing signatures are checked before adding a bank.
    sources=defaultdict(list)
    oldshap=[(n,v) for n,v in old['nodes'].items() if v['kind'] in ['shap','risk_shap']]
    for name,node in g['nodes'].items():
        if node['kind'] not in ['shap','risk_shap','shap_shard','risk_shard']:continue
        entries=[];seen=set();p=node['params']
        for on,ov in oldshap:
            q=ov['params']
            if ns[node['deps'][0]]!=os[ov['deps'][0]] or ns[node['deps'][1]]!=os[ov['deps'][1]]:continue
            if any(p[k]!=q[k] for k in ['model_id','bg','seed','kernel_nsamples','tolerance']):continue
            physical,key=owner(ss,ov['key']);ident=(str(physical.root),key)
            if ident in seen:continue
            seen.add(ident);entries.append({'store':str(ss.root),'key':ov['key'],'source_name':on,
                'model_signature':ns[node['deps'][0]],'prep_signature':ns[node['deps'][1]]})
        if entries:sources[name]=entries
    info={'source_run':str(ss.root.parent),'source_code_hash':m['code_hash'],'source_manifest_hash':hash_file(ss.root.parent/'manifest.json'),
          'source_plan_hash':hash_file(ss.root.parent/'plan.json'),'protocol':PROTOCOL,'mapping':mapping,'recomputed':new,
          'analyses':analyses,'patient_sources':dict(sources),'scientific_signatures':ns}
    target=json.loads((root/'manifest.json').read_text())
    if target.get('budget_correction') and target['budget_correction']!=info:raise ValueError('Budget lineage changed')
    target['budget_correction']=info
    target['correction']={'source_run':info['source_run'],'source_manifest_hash':info['source_manifest_hash'],'source_plan_hash':info['source_plan_hash'],
         'source_code_hash':m['code_hash'],'original_source_code_hash':m.get('correction',{}).get('original_source_code_hash',m['code_hash']),
         'imported':list(mapping),'recomputed':new,'analysis_sources':{}}
    atomic_json(root/'manifest.json',target);atomic_json(root/'budget_import_audit.json',info)
    print('BUDGET IMPORTED',len(mapping),'TO COMPUTE',len(new),flush=True)
    return info

_BANK={}
def reuse_patient(node,prep,bx,row,ex,spec,c,store):
    info=c['_budget_correction'];entries=info['patient_sources'].get(node['name'],[])
    conditions=spec['group'];bg_hash=hash_frame(bx)
    for entry in entries:
        identity=(entry['store'],entry['key'])
        if identity not in _BANK:
            ss=Store(entry['store']);old=ss.load(entry['key']);lookup={str(v):i for i,v in enumerate(old['patients'].observation_id)}
            _BANK[identity]=(ss,old,lookup)
        ss,old,lookup=_BANK[identity];i=lookup.get(str(row.observation_id))
        if i is None:continue
        if old['background_hash']!=bg_hash or old['features']!=prep['preprocessor'].keep:raise ValueError('Budget patient input schema/background')
        if entry['model_signature']!=info['scientific_signatures'][node['deps'][0]] or entry['prep_signature']!=info['scientific_signatures'][node['deps'][1]]:raise ValueError('Budget patient model/prep mismatch')
        physical,key=owner(ss,old['row_keys'][i]);cert=json.loads((physical.directory(key)/'complete.json').read_text());previous=cert['spec']
        if previous['input']!=hash_frame(ex) or previous['patient_id']!=str(row.patient_id) or previous['observation_id']!=str(row.observation_id):raise ValueError('Budget patient lineage')
        for k in ['bg_hash','shap_seed','kernel_nsamples','rng','tolerance']:
            if previous['group'][k]!=conditions[k]:raise ValueError('Budget patient SHAP parameters differ')
        reference(store,hash_obj(spec),physical,key);return True
    return False

def verify_budget(root):
    root=Path(root);m=json.loads((root/'manifest.json').read_text());g=json.loads((root/'plan.json').read_text());info=m['budget_correction'];source=Path(info['source_run'])
    if hash_file(source/'manifest.json')!=info['source_manifest_hash'] or hash_file(source/'plan.json')!=info['source_plan_hash']:raise ValueError('Budget source changed')
    old=json.loads((source/'plan.json').read_text());ns=signatures(g);os=signatures(old);store=Store(root/'checkpoints')
    if ns!=info['scientific_signatures']:raise ValueError('Budget scientific graph changed')
    for name,origin in info['mapping'].items():
        if ns[name]!=os[origin] or not store.valid(g['nodes'][name]['key']):raise ValueError('Budget imported job mismatch')
    contexts=[]
    for name,node in g['nodes'].items():
        if node['kind']!='teacher':continue
        p=node['params'];expected=10000 if p['index']==0 or name.split('/')[1]=='context_local_10000' else 2500
        if p['cap']!=expected:raise ValueError('Wrong realized protocol cap: '+name)
        result=store.load(node['key']);md=result['metadata']
        if md['configured_cap']!=expected or md['context_rows']>expected:raise ValueError('Teacher output cap mismatch')
        contexts.append({'task':name,'cap':expected,'rows':md['context_rows'],'patients':int(md['context_patients'])})
    if g['seeds']!=[42,46,47] or g['orders']!=['1234','4321','2413']:raise ValueError('Unapproved seeds/orders')
    if any('/kernel_budget_' in n or '/context_seed_' in n for n in g['nodes']):raise ValueError('Excluded extension entered target')
    value={'state':'passed','protocol':PROTOCOL,'source_preserved':True,'semantic_imports_checked':len(info['mapping']),
           'teacher_contexts':contexts,'recomputed_tasks':info['recomputed'],'scope':'Model/preprocessing/input/dependency signatures, preserved original lineage, requested and realized context caps; full DAG/statistical verifiers run separately.'}
    write_json(root/'budget_verification.json',value);return value

def execute(source,cpu_workers=2):
    source=Path(source).resolve();active=ROOT/'active_budget_correction.json';v={'source_run':str(source),'protocol':PROTOCOL}
    if active.exists() and json.loads(active.read_text())!=v:raise ValueError('Budget active source/protocol differs')
    if not active.exists():atomic_json(active,v)
    print('BUDGET SOURCE AUDIT START',source,flush=True)
    m,old,ss=audit_source(source);c=configuration(m,cpu_workers)
    from .experiment_runner import resolve_run,run
    from .experiment_plan import plan
    root=resolve_run(c,m['input_hash']);g=plan(c,hash_obj(code_files()),m['input_hash'])
    with lock(root/'budget_import.lock.json'):
        path=root/'plan.json'
        if path.exists() and json.loads(path.read_text())!=g:raise ValueError('Budget plan changed')
        if not path.exists():atomic_json(path,g)
        info=install_references(root,g,m,old,ss)
    print('BUDGET EXPERIMENT',root,flush=True);run(root,g,cpu_workers=cpu_workers)
    from .finalize import finalize
    finalize(root)
    if hash_file(source/'manifest.json')!=info['source_manifest_hash'] or hash_file(source/'plan.json')!=info['source_plan_hash']:raise ValueError('Original changed during correction')
    print('BUDGET CORRECTION VERIFIED',root,flush=True);return root
