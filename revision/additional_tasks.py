"""Additional high-risk analysis and narrowly certified per-patient SHAP reuse."""
from copy import deepcopy
import numpy as np
from .io import hash_obj,hash_frame,write_json,save_frame
from .task_store import Store

_candidates={}
def reuse_patient(node,prep,bx,row,ex,spec,c,store):
    if c.get('_budget_correction'):
        from .budget_correction import reuse_patient as budget_reuse
        return budget_reuse(node,prep,bx,row,ex,spec,c,store)
    info=c.get('_additional_import',{});p=node['params'];entry=info.get('patient_sources',{}).get(node['name'].split('/')[0]+'/'+p['model_id'])
    if not entry or node['name'].split('/')[1].startswith('seed_'):return False
    # Restrict reuse to base models/preprocessing, identical explanation budget and actual background.
    if node['deps'][0]!=entry['model'] or node['deps'][1]!=entry['prep']:return False
    if p['bg']!=entry['bg'] or p['seed']!=entry['seed'] or p['kernel_nsamples']!=entry['kernel_nsamples'] or p['tolerance']!=entry['tolerance']:return False
    identity=(entry['store'],entry['key'])
    if identity not in _candidates:
        ss=Store(entry['store']);old=ss.load(entry['key'])
        _candidates[identity]=(ss,old,{str(v):i for i,v in enumerate(old['patients'].observation_id)})
    ss,old,mapping=_candidates[identity];i=mapping.get(str(row.observation_id))
    if i is None:return False
    if old['background_hash']!=hash_frame(bx) or old['features']!=prep['preprocessor'].keep:raise ValueError('Patient reuse background/schema mismatch')
    from .extended_checks import owner
    origin,key=owner(ss,old['row_keys'][i]);import json
    cert=json.loads((origin.directory(key)/'complete.json').read_text(encoding='utf-8'));previous=cert['spec']
    if previous['input']!=hash_frame(ex) or previous['patient_id']!=str(row.patient_id):raise ValueError('Patient reuse input mismatch')
    for k in ['bg_hash','shap_seed','kernel_nsamples','rng','tolerance']:
        if previous['group'][k]!=spec['group'][k]:raise ValueError('Patient reuse SHAP condition mismatch')
    from .correction import reference
    reference(store,hash_obj(spec),ss,old['row_keys'][i]);return True

def perform_additional(node,dep,c,store,out):
    p=node['params']
    if node['kind']=='risk_select':
        pr=dep[0];test=pr['aligned'][pr['aligned'].partition.eq('test')]
        aa,bb=dep[1]['evaluation']['raw'],dep[2]['evaluation']['raw']
        if len(aa)!=len(test) or len(bb)!=len(test):raise ValueError('High-risk/test alignment')
        selected=(aa>=p['threshold'])|(bb>=p['threshold'])
        eligible=test.loc[selected].sort_values('observation_id').drop_duplicates('patient_id',keep='first')
        # This reduction selects one observation per patient for explanation, not data deduplication.
        from .shap_runner import patient_sample
        patients=patient_sample(eligible,p['max_patients'],p['selection_seed']) if len(eligible)>p['max_patients'] else eligible.copy()
        policy={**p,'test_observations':len(test),'test_patients':int(test.patient_id.nunique()),
                'qualifying_observations':int(selected.sum()),'qualifying_patients':len(eligible),'explained_patients':len(patients),
                'selection':'Either paired RAW prediction >= unchanged threshold; no outcomes used for selection; one first qualifying observation per patient; sample without replacement only if over cap',
                'interpretation':'Conditional high-risk explanation population; separate from random all-test population'}
        save_frame(out/'selection.csv',patients[['patient_id','observation_id','in_hospital_mortality']]);write_json(out/'selection_policy.json',policy)
        return {'patients':patients,'policy':policy}
    a,b=dep[1:];selection=dep[0]
    if a['patients'].observation_id.tolist()!=b['patients'].observation_id.tolist() or a['background_hash']!=b['background_hash']:raise ValueError('High-risk SHAP pairing')
    if not np.all((a['probability']>=c['training']['validation_threshold'])|(b['probability']>=c['training']['validation_threshold'])):raise ValueError('Explained high-risk predicate mismatch')
    if len(a['patients'])<2:
        result={'status':'undefined_insufficient_patients','selected_patients':len(a['patients']),'selection':selection['policy']}
    else:
        from .experiment_statistics import explanation_bootstrap,permutation
        from .explanation_metrics import compare
        point,local=compare(a['values'],b['values'],a['features'],c)
        local.insert(0,'observation_id',a['patients'].observation_id.to_numpy());local.insert(1,'patient_id',a['patients'].patient_id.to_numpy())
        save_frame(out/'local.csv',local)
        result={'status':'estimated','selection':selection['policy'],'point':point,
                'bootstrap':explanation_bootstrap(a['values'],b['values'],a['patients'],a['features'],c,store,{'code':node['spec']['code'],'risk_selection':hash_obj(selection['policy'])}),
                'permutation':permutation(a['values'],b['values'],c,store,{'code':node['spec']['code']})}
    write_json(out/'high_risk_statistics.json',result)
    return result
