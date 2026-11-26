"""Independent arithmetic/input checks and separate publication of additional risk analyses."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .io import hash_file,hash_obj,write_json,save_frame
from .task_store import Store
from .dag_verify import check_bootstrap,close

def verify_additional(root):
    root=Path(root);m=json.loads((root/'manifest.json').read_text(encoding='utf-8'));g=json.loads((root/'plan.json').read_text(encoding='utf-8'));c=m['config'];store=Store(root/'checkpoints');checks=[]
    for name,node in g['nodes'].items():
        if not store.valid(node['key']):raise ValueError('Incomplete additional task: '+name)
        if node['kind']=='risk_select':
            result=store.load(node['key']);pr=store.load(g['nodes'][node['deps'][0]]['key']);test=pr['aligned'][pr['aligned'].partition.eq('test')]
            ev=[store.load(g['nodes'][n]['key'])['evaluation']['raw'] for n in node['deps'][1:]]
            high=(ev[0]>=node['params']['threshold'])|(ev[1]>=node['params']['threshold'])
            eligible=test.loc[high].sort_values('observation_id').drop_duplicates('patient_id',keep='first')
            from .shap_runner import patient_sample
            cap=node['params']['max_patients'];expected=patient_sample(eligible,cap,node['params']['selection_seed']) if len(eligible)>cap else eligible
            if expected.observation_id.tolist()!=result['patients'].observation_id.tolist() or result['policy']['qualifying_patients']!=len(eligible):raise ValueError('Independent high-risk selection')
            if result['patients'].patient_id.duplicated().any():raise ValueError('Duplicate explained risk patient')
            checks.append({'task':name,'qualifying_patients':len(eligible),'explained_patients':len(expected)})
        if node['kind'] in ['shap','risk_shap']:
            result=store.load(node['key']);p=node['params']
            for key in result['row_keys']:
                md=store.load(key)['metadata']
                if md['algorithm']=='kernel' and md['kernel_nsamples']!=p['kernel_nsamples']:raise ValueError('Kernel budget not actually applied')
            if node['kind']=='risk_shap':
                from .shap_runner import patient_sample
                from .io import hash_frame
                pr=store.load(g['nodes'][node['deps'][1]]['key']);selection=store.load(g['nodes'][node['deps'][2]]['key'])
                bg=patient_sample(pr['aligned'][pr['aligned'].partition.eq('private')],p['bg'],p['seed'])
                if result['patients'].observation_id.tolist()!=selection['patients'].observation_id.tolist() or result['background_hash']!=hash_frame(pr['xt'].loc[bg.index]):raise ValueError('Risk SHAP input lineage')
                if result['values'].shape!=(len(selection['patients']),len(pr['preprocessor'].keep)) or not np.isfinite(result['values']).all():raise ValueError('Risk SHAP shape')
                close(result['probability']-result['expected']-result['values'].sum(axis=1),result['residual'],'Risk additivity residual')
                if len(result['residual']) and max(abs(result['residual']))>p['tolerance']:raise ValueError('Risk additivity failure')
        if node['kind']=='risk_analysis':
            result=store.load(node['key']);a,b=[store.load(g['nodes'][n]['key']) for n in node['deps'][1:]]
            if a['patients'].observation_id.tolist()!=b['patients'].observation_id.tolist() or a['background_hash']!=b['background_hash']:raise ValueError('Risk pairing')
            if not np.all((a['probability']>=c['training']['validation_threshold'])|(b['probability']>=c['training']['validation_threshold'])):raise ValueError('Risk eligibility predicate')
            if len(a['patients'])>=2:
                close(spearmanr(abs(a['values']).mean(0),abs(b['values']).mean(0)).statistic,result['point']['srcc'],'Independent high-risk SRCC')
                check_bootstrap(result['bootstrap'],c);null=result['permutation']
                if null['status']=='estimated':
                    if len(null['null'])!=c['statistics']['permutations']:raise ValueError('Risk permutation count')
                    close((sum(abs(v)>=abs(null['observed_srcc'])-1e-14 for v in null['null'])+1)/(len(null['null'])+1),null['p_value'],'Risk permutation arithmetic')
    if m.get('partial_reuse'):
        from .partial_reuse import audit
        audit(m['partial_reuse']['source_run'])
    info=m.get('additional_import')
    if info:
        source=Path(info['source_run'])
        if hash_file(source/'manifest.json')!=info['source_manifest_hash'] or hash_file(source/'plan.json')!=info['source_plan_hash']:raise ValueError('Original source provenance changed')
    report={'state':'passed','protocol':c['additional_experiments'],'risk_selections':checks,'all_kernel_patient_budgets_checked':True,
            'source_preserved':True,'scope':'Risk selection independent reconstruction, paired patients/backgrounds, SHAP schema/additivity, actual Kernel budgets, SRCC and CI arithmetic; existing full DAG verifier checks standard scenarios.'}
    write_json(root/'additional_verification.json',report);return report

def extend_additional_export(root,out):
    root=Path(root);out=Path(out);m=json.loads((root/'manifest.json').read_text(encoding='utf-8'));g=json.loads((root/'plan.json').read_text(encoding='utf-8'));store=Store(root/'checkpoints');risk=[];ci=[];kernel=[];deltas=[]
    for name,node in g['nodes'].items():
        if node['kind']=='risk_analysis':
            result=store.load(node['key']);common={'dataset':node['params']['dataset'],'scenario':node['params']['label'],'cl':node['params']['pair'][0],'fl':node['params']['pair'][1]}
            risk.append({**common,**result['selection'], 'status':result['status'],**result.get('point',{})})
            if result['status']=='estimated':
                ci.extend({**common,'metric':metric,**summary} for metric,summary in result['bootstrap']['metrics'].items())
        if node['kind']=='shap' and node['name'].split('/')[1].startswith('kernel_budget_'):
            result=store.load(node['key']);kernel.append({'task':name,'model':node['params']['model_id'],'kernel_nsamples':node['params']['kernel_nsamples'],'explained_patients':len(result['patients']),'background_patients':node['params']['bg']})
            ds=name.split('/')[0];mid=node['params']['model_id'];base=store.load(g['nodes'][f'{ds}/base/shap/{mid}']['key'])
            if base['patients'].observation_id.tolist()!=result['patients'].observation_id.tolist() or base['background_hash']!=result['background_hash']:raise ValueError('Kernel convergence input mismatch')
            aa=abs(base['values']).mean(0);bb=abs(result['values']).mean(0)
            deltas.append({'dataset':ds,'model':mid,'kernel_nsamples':node['params']['kernel_nsamples'],'baseline_nsamples':base['params']['kernel_nsamples'],
                'importance_srcc_to_baseline':spearmanr(aa,bb).statistic,'mean_absolute_attribution_change':float(abs(base['values']-result['values']).mean()),
                'mean_importance_l1_change':float(abs(aa-bb).mean()),'interpretation':'Same model/background/patients; diagnostic comparison, no pre-set acceptance threshold'})
    save_frame(out/'additional_high_risk_points.csv',pd.DataFrame(risk));save_frame(out/'additional_high_risk_ci.csv',pd.DataFrame(ci));save_frame(out/'additional_kernel_budgets.csv',pd.DataFrame(kernel));save_frame(out/'additional_kernel_convergence.csv',pd.DataFrame(deltas))
    write_json(out/'additional_protocol.json',{'protocol':m['config']['additional_experiments'],'import':m.get('additional_import'),'results_policy':'Original results retained; all new specified conditions reported, with high-risk population distinct from random all-test explanations.'})
