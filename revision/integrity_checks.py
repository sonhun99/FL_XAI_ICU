"""완결성 검사: 결과 key, 환자·특징 정렬, 해시, 실제 행 수와 반복 수."""
import json
from itertools import product
import numpy as np
import pandas as pd
from .io import hash_file,write_json,hash_frame
from .models import PAIRS
from .splits import validate
from .analysis_design import settings,model_ids,anchor,context_cases,order_cases

MODELS=sorted({m for a,b,_ in PAIRS for m in [a,b]})
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def csv(p):return pd.read_csv(p,dtype={k:str for k in ['patient_id','observation_id','admission_id','stay_id','hospital_id','client_id']},keep_default_na=False,float_precision='round_trip')

def check(root,c,stage):
    errors=[];expected=[];undefined=[];checked=[]
    def require(condition,message):
        if not condition:errors.append(message)
    def present(base,files):
        missing=[str((base/n).relative_to(root)) for n in files if not (base/n).is_file()];errors.extend(missing);return not missing
    def performance(base):
        if not present(base,['evaluation/performance_points.csv','models/artifact_hashes.json']):return
        table=csv(base/'evaluation'/'performance_points.csv');keys=list(zip(table.model,table.probability))
        wanted=set(product(MODELS,['raw','validation_calibrated']))
        require(len(keys)==len(wanted) and set(keys)==wanted,f'{base}: missing/duplicate performance keys')
        require({'auroc','auprc_ap','sensitivity','specificity','ppv','npv','f1','balanced_accuracy','brier','log_loss'}<=set(table),f'{base}: missing metrics')
        for name,digest in read(base/'models'/'artifact_hashes.json').items():
            f=base/'models'/name;require(f.is_file() and hash_file(f)==digest,f'{base}: model artifact changed {name}')
        for i in range(1,5):
            for kind in ['raw','validation_calibrated']:
                files=[f'evaluation/pair{i}_{kind}_bootstrap.json']
                if c['sensitivity']['dca']:files += [f'evaluation/pair{i}_{kind}_dca_bootstrap.json',f'evaluation/pair{i}_{kind}_dca.png']
                present(base,files)
    def setting(base,bg,n,expected_models=MODELS):
        if not present(base,['background_manifest.csv','explained_manifest.csv','explanation_manifest.json','pair_points.csv']):return
        b=csv(base/'background_manifest.csv');p=csv(base/'explained_manifest.csv')
        require(len(b)==bg and b.patient_id.nunique()==bg,f'{base}: background count mismatch')
        require(len(p)==n and p.patient_id.nunique()==n,f'{base}: explained count mismatch')
        require(set(b.patient_id).isdisjoint(p.patient_id),f'{base}: background/test overlap')
        points=csv(base/'pair_points.csv');keys=list(zip(points.cl,points.fl,points.comparison))
        expected_pairs=[pair for pair in PAIRS if pair[0] in expected_models and pair[1] in expected_models]
        require(len(keys)==len(expected_pairs) and set(keys)==set(expected_pairs),f'{base}: missing/duplicate comparator')
        meta=read(base/'explanation_manifest.json');require(set(meta['models'])==set(expected_models),f'{base}: missing explained model')
        for mid in expected_models:
            if not present(base,[f'{mid}_shap.npz',f'{mid}_ranking.csv']):continue
            with np.load(base/f'{mid}_shap.npz',allow_pickle=False) as z:
                require(z['values'].shape==(n,len(z['feature_names'])) and np.isfinite(z['values']).all(),f'{base}/{mid}: invalid SHAP shape/values')
                require(z['observation_ids'].tolist()==p.observation_id.tolist() and z['patient_ids'].tolist()==p.patient_id.tolist(),f'{base}/{mid}: patient alignment mismatch')
                require(csv(base/f'{mid}_ranking.csv').feature_id.tolist()==z['feature_names'].tolist(),f'{base}/{mid}: feature alignment mismatch')
        for i,(a,b,pair) in enumerate(PAIRS,1):
            if a not in expected_models or b not in expected_models:continue
            if not present(base,[f'pair{i}_statistics.json',f'pair{i}_local.csv']):continue
            value=read(base/f'pair{i}_statistics.json')
            require((value['cl'],value['fl'],value['comparison'])==(a,b,pair),f'{base}: comparator metadata mismatch')
            require(len(value['bootstrap']['draw_hashes'])==c['statistics']['bootstrap'],f'{base}: incomplete bootstrap')
            null=value['permutation']
            if null['status']=='estimated':require(null['B']==c['statistics']['permutations'] and len(null['null'])==c['statistics']['permutations'],f'{base}: incomplete permutation draws')
            for metric,r in value['bootstrap']['metrics'].items():
                require(r['valid_replicates']+r['invalid_replicates']==c['statistics']['bootstrap'],f'{base}: bootstrap counts mismatch')
                if r['status']=='undefined':undefined.append({'artifact':str(base.relative_to(root)),'metric':metric,'reason':r['reason']})
            require(csv(base/f'pair{i}_local.csv').observation_id.tolist()==p.observation_id.tolist(),f'{base}: local row alignment mismatch')
        checked.append(str(base.relative_to(root)))
    for ds in c['datasets']:
        if stage in ['audit','extract']:continue
        for variant,seed in product(c['cohort_variants'][ds],c['training']['seeds']):
            base=root/ds/variant/f's{seed}';expected.append({'dataset':ds,'variant':variant,'training_seed':seed})
            if not present(base,['split_manifest.csv','partition_counts.csv','dpub_provenance.json','completion.json']):continue
            manifest=csv(base/'split_manifest.csv');manifest['in_hospital_mortality']=manifest.in_hospital_mortality.astype(int)
            try:validate(manifest)
            except ValueError as exc:errors.append(f'{base}: {exc}')
            counts=csv(base/'partition_counts.csv');require(int(counts.stays.astype(int).sum())==len(manifest),f'{base}: partition count mismatch')
            prov=read(base/'dpub_provenance.json');dev=manifest[manifest.partition.isin(['private','dpub'])].patient_id.nunique()
            pub=manifest[manifest.partition.eq('dpub')].patient_id.nunique()
            require(prov['development_patients']==dev and prov['dpub_patients']==pub and pub==int(np.ceil(dev*c['split']['dpub_fraction_of_train_patients'])),f'{base}: Dpub formula mismatch')
            if stage!='split':performance(base)
            if stage!='all':continue
            e=c['explanation']
            for bg,n,ss in settings(c,seed):setting(base/'explanations'/f'bg{bg}_n{n}_s{ss}',bg,n,model_ids(c,seed))
            if c['order']['enabled'] and anchor(c,seed) and present(base,['orders/order_status.json','orders/order_results.csv']):
                info=read(base/'orders'/'order_status.json');rows=csv(base/'orders'/'order_results.csv')
                ids=sorted(manifest.loc[manifest.partition.eq('private'),'client_id'].unique())
                n_orders=len(order_cases(ids,c))
                require(info['orders_per_algorithm']==n_orders,f'{base}: wrong requested client-order count')
                require(len(rows)==2*info['orders_per_algorithm'] and not rows.duplicated(['model','order_index']).any(),f'{base}: incomplete/duplicate client orders')
                require(not rows.duplicated(['model','order']).any(),f'{base}: duplicate client-order schedules')
                for kind in ['lightgbm','xgboost']:
                    for i in range(1,info['orders_per_algorithm']+1):present(base,[f'orders/{kind}_order_{i}/statistics.json',f'orders/{kind}_order_{i}/local_metrics.csv'])
            cases=context_cases(c,seed)
            if cases and present(base,['context/status.json']):
                status=read(base/'context'/'status.json');wanted=[f'{mode}_{cap}' for mode,cap in cases]
                require(status.get('state')=='complete' and status.get('completed_scenarios')==wanted,f'{base}: incomplete context scenarios')
                for label in wanted:
                    scenario=base/'context'/label;present(scenario,['scenario.json']);performance(scenario)
                    if (scenario/'scenario.json').is_file():require(read(scenario/'scenario.json')['split_manifest_hash']==hash_frame(manifest),f'{scenario}: context split changed')
                    setting(scenario/'explanations',e['primary_background'],e['primary_patients'],model_ids(c,seed,context=True))
            if present(base,['conditional/scope.json']):
                for key,value in read(base/'conditional'/'scope.json').items():
                    if value['state']=='not_adopted':require(bool(value.get('reason')),f'{base}: missing nonexecution reason {key}')
    write_json(root/'consistency_report.json',{'state':'passed' if not errors else 'failed','expected_cohort_seed_runs':expected,
        'missing_artifacts':errors,'verified_explanation_settings':checked,'undefined_statistics':undefined,
        'checks':'result keys, patient/feature alignment, model hashes, sample and bootstrap counts, partition/Dpub accounting, order/context completeness',
        'scope':'code artifacts; full research and manuscript verification remain separate'})
    if errors:raise ValueError(f'{len(errors)} consistency violations; report/release blocked; see consistency_report.json')
    return expected
