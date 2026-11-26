"""Complete supplementary tables from existing outputs; no model/SHAP fitting."""
from pathlib import Path
from datetime import datetime
import json
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from scipy.stats import rankdata
from .task_store import Store
from .io import save_frame,write_json,hash_file
from .dag_verify import artifact_directory
from .extended_checks import owner
from .models import PAIRS

def diagnostic_details(y,p,original):
    row=dict(original)
    if 'intercept' not in original or 'slope' not in original:return row
    x=np.column_stack([np.ones(len(p)),logit(np.clip(p,1e-8,1-1e-8))]);y=np.asarray(y,float);b=np.array([original['intercept'],original['slope']])
    def fun(v):
        z=x@v;return float(np.sum(np.logaddexp(0,z)-y*z))
    def jac(v):return x.T@(expit(x@v)-y)
    def hess(v):
        q=expit(x@v);return x.T@((q*(1-q))[:,None]*x)
    fit=minimize(fun,b,jac=jac,hess=hess,method='trust-exact',options={'gtol':1e-7,'maxiter':50})
    row.update(original_gradient_infinity_norm=float(np.max(np.abs(jac(b)))),original_hessian_condition_number=float(np.linalg.cond(hess(b))),
        independent_solver='trust-exact; analytic gradient/Hessian',independent_gtol=1e-7,independent_success=bool(fit.success),
        independent_status=int(fit.status),independent_message=str(fit.message),independent_iterations=int(fit.nit),
        independent_intercept=float(fit.x[0]),independent_slope=float(fit.x[1]),maximum_parameter_difference=float(np.max(np.abs(fit.x-b))),
        original_objective=fun(b),independent_objective=float(fit.fun),
        policy='Original estimate/status retained; independent test-data diagnostic is not applied as recalibration')
    return row

def ranking(shap):
    v=np.abs(shap['values']).mean(axis=0);return pd.DataFrame({'feature_id':shap['features'],'importance':v,'rank':rankdata(-v,method='average'),
        'normalized_importance':v/v.sum() if v.sum() else np.nan})

def extend_export(root,out):
    root=Path(root);out=Path(out);m=json.loads((root/'manifest.json').read_text(encoding='utf-8'));g=json.loads((root/'plan.json').read_text(encoding='utf-8'));c=m['config'];store=Store(root/'checkpoints')
    counts=[];dpub=[];clients=[];orders=[];lineage=[];local=[];rank_pairs=[];diagnostics=[];rank_cache={}
    def ranks(name):
        key=g['nodes'][name]['key']
        if key not in rank_cache:rank_cache[key]=ranking(store.load(key))
        return rank_cache[key]
    for name,node in g['nodes'].items():
        kind=node['kind'];p=node['params'];ds=name.split('/')[0];scenario=name.split('/')[1]
        if kind=='prepare':
            r=store.load(node['key']);a=r['aligned']
            def unique(group,col):
                if col not in group:return None
                s=group[col];s=s[s.notna()&s.astype(str).ne('')];return int(s.nunique()) if len(s) else None
            for part,group in a.groupby('partition'):
                counts.append({'dataset':ds,'scenario':scenario,'partition':part,'patients':int(group.patient_id.nunique()),'observations':len(group),
                    'admissions':unique(group,'admission_id'),'stays':unique(group,'stay_id'),'availability_note':'null when source identifier unavailable'})
            private=a[a.partition.eq('private')];pub=a[a.partition.eq('dpub')];development=private.patient_id.nunique()+pub.patient_id.nunique()
            dpub.append({'dataset':ds,'scenario':scenario,'development_patients':int(development),'fraction':c['split']['dpub_fraction_of_train_patients'],
                'formula':'ceil(fraction * development_unique_patients)','expected_dpub_patients':int(np.ceil(development*c['split']['dpub_fraction_of_train_patients'])),
                'actual_dpub_patients':int(pub.patient_id.nunique()),'actual_dpub_observations':len(pub),'source':'internal disjoint auxiliary clinical cohort; not freely public'})
            for index,client in enumerate(sorted(private.client_id.unique()),1):
                group=private[private.client_id.eq(client)];sites=sorted(group.hospital_id.dropna().astype(str).unique().tolist()) if 'hospital_id' in group else []
                clients.append({'dataset':ds,'scenario':scenario,'client_number':index,'actual_client_id':str(client),'hospital_ids':json.dumps(sites),
                    'patients':int(group.patient_id.nunique()),'observations':len(group),'mortality':float(group.in_hospital_mortality.mean())})
        if kind=='tree':
            r=store.load(node['key']);orders.append({'dataset':ds,'scenario':scenario,'model':p['model_id'],'configured_order':p['order'],
                'actual_client_order':json.dumps([str(i) for i in r['metadata']['order']]),'requested_trees':r['metadata']['requested_trees'],'actual_trees':r['metadata']['actual_trees']})
        if kind in ['teacher','predict']:
            r=store.load(node['key'])
            if 'evaluation' in r:
                prep_name=node['deps'][0] if kind=='teacher' else node['deps'][1];pr=store.load(g['nodes'][prep_name]['key']);a=pr['aligned'];y=a[a.partition.eq('test')].in_hospital_mortality.to_numpy();ev=r['evaluation']
                mid='tabpfn_cl' if kind=='teacher' else g['nodes'][node['deps'][0]]['params']['model_id']
                for probability,original in ev['diagnostics'].items():diagnostics.append({'dataset':ds,'scenario':scenario,'model':mid,'probability':probability,**diagnostic_details(y,ev[probability],original)})
        if kind!='analysis':continue
        directory=artifact_directory(store,node['key'])
        for mid,shap_name in p['shap'].items():
            n=g['nodes'][shap_name];origin,original_key=owner(store,n['key']);model_origin,model_key=owner(store,g['nodes'][p['models'][mid]]['key'])
            lineage.append({'dataset':ds,'scenario':scenario,'model':mid,'shap_task':shap_name,'current_shap_key':n['key'],'original_shap_store':str(origin.root),
                'original_shap_key':original_key,'original_model_store':str(model_origin.root),'original_model_key':model_key,
                'background_patients':n['params']['bg'],'explained_patients':n['params']['n'],'shap_seed':n['params']['seed'],
                'reuse_note':'Scenario can refer to base computation when conditions are identical; no new computation implied'})
        for index,(left,right,comparison) in enumerate(PAIRS,1):
            common={'dataset':ds,'scenario':scenario,'cl':left,'fl':right,'comparison':comparison}
            a=ranks(p['shap'][left]);b=ranks(p['shap'][right]);merged=a.merge(b,on='feature_id',suffixes=('_cl','_fl'),validate='one_to_one');merged['rank_difference_fl_minus_cl']=merged.rank_fl-merged.rank_cl
            for k,v in common.items():merged[k]=v
            rank_pairs.append(merged)
            frame=pd.read_csv(directory/f'pair{index}_local.csv',float_precision='round_trip')
            for population,subset in [('all',frame),('high_risk',frame[frame.high_risk])]:
                for metric in subset.select_dtypes(include='number').columns:
                    if metric in ['patient_id','observation_id']:continue
                    values=subset[metric].to_numpy(float);values=values[np.isfinite(values)]
                    row={**common,'population':population,'metric':metric,'patients':len(subset),'valid_values':len(values)}
                    if len(values):row.update(mean=float(np.mean(values)),median=float(np.median(values)),minimum=float(np.min(values)),maximum=float(np.max(values)),
                        q10=float(np.quantile(values,.1)),q25=float(np.quantile(values,.25)),q75=float(np.quantile(values,.75)),q90=float(np.quantile(values,.9)))
                    local.append(row)
    for name,rows in [('partition_patient_admission_stay_counts',counts),('dpub_formula_and_counts',dpub),('client_hospital_mapping',clients),('actual_client_orders',orders),
                      ('scenario_computation_provenance',lineage),('local_and_high_risk_distributions',local),('calibration_optimization_details',diagnostics)]:save_frame(out/(name+'.csv'),pd.DataFrame(rows))
    save_frame(out/'paired_feature_rankings.csv',pd.concat(rank_pairs,ignore_index=True))
    (out/'extended_README.md').write_text('# 보충 자료의 출처와 해석\n\nscenario_computation_provenance는 시나리오마다 실제 사용한 모델/SHAP checkpoint와 원 계산 경로를 연결. 동일한 기본 계산을 사용하는 사이드 비교는 그 출처를 명시. paired_feature_rankings에는 CL/FL 중요도·정규화 중요도·평균 동점 순위와 FL−CL 순위 차이 수록.\n\nDpub 산식은 개발 환자 수에 대한 올림이며 관측치 비율과 구분. client_hospital_mapping과 actual_client_orders로 번호와 실제 병원/순서 대조. admissions/stays가 null인 경우 원천 식별자가 없는 것이며 0건을 뜻하지 않음.\n\n보정 상세 표의 원래 진단 값과 warning 상태는 유지. 독립 해석적 gradient/Hessian 최적화는 검사 결과이며 기존 Platt 보정이나 예측을 변경하지 않음. 국소 지표는 전체/고위험 환자의 요약 분포이며 적은 고위험 환자 수의 한계를 없애지 않음.\n',encoding='utf-8')
    write_json(out/'extended_output_hashes.json',{p.name:hash_file(p) for p in out.iterdir() if p.is_file() and p.name!='extended_output_hashes.json'})
    print('EXTENDED PUBLICATION EXPORT',out,flush=True)
