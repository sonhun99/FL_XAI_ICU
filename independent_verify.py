"""최종 산출물 복원·가산성 분포·context 그룹/예산·원본 보존의 독립 검사."""
from pathlib import Path
from datetime import datetime
import sys,json,pickle
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from revision.io import ROOT,write_json,hash_file,hash_obj,code_files
from revision.models import restore
from revision.integrity_checks import check
from revision.splits import validate

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def csv(p,preserve_empty=False):return pd.read_csv(p,dtype={k:str for k in ['observation_id','patient_id','admission_id','stay_id','hospital_id','client_id']},float_precision='round_trip',keep_default_na=not preserve_empty)

def verify(run):
    if (Path(run)/'plan.json').exists():
        from revision.dag_verify import verify as verify_dag
        return verify_dag(run)
    manifest=read(run/'manifest.json');c=manifest['config'];assert manifest['state'] in ('passed','analysis_complete')
    from revision.config import validate as validate_config
    validate_config(c)
    assert manifest['code_hash']==hash_obj(code_files()),'Final execution used different code'
    outputs=read(run/'output_hashes.json')
    for name,digest in outputs.items():assert hash_file(run/name)==digest,name
    from ubuntu_preflight import verify_package
    verify_package()
    baseline=read(ROOT/'baseline_manifest.json');previous_outputs={}
    original=Path(baseline['source'])
    preservation='not_checked_source_not_present'
    original_verified=0
    if original.is_dir():
        for name,digest in baseline['files'].items():assert hash_file(original/name)==digest,name
        original_verified=len(baseline['files']);preservation='passed'
    checks=[];budgets=[];residuals=[]
    for ds in c['datasets']:
        for variant in c['cohort_variants'][ds]:
            cohort=csv(run/ds/variant/'selected_cohort.csv')
            for seed in c['training']['seeds']:
                base=run/ds/variant/f's{seed}';m=csv(base/'split_manifest.csv',preserve_empty=True);validate(m)
                contexts=[('primary',base)]+[(p.name,p) for p in (base/'context').iterdir() if p.is_dir()]
                for label,p in contexts:
                    models,prep=restore(p/'models',c,seed)
                    # Match the original first inference batch before checking saved probabilities.
                    # A four-row batch instead of the original 64-row batch is a distinct float32 GPU operation.
                    test=cohort.set_index('observation_id').loc[m.loc[m.partition.eq('test'),'observation_id']].head(c['training']['teacher_predict_batch_size'])
                    x=prep.transform(test)
                    for mid,model in models.items():
                        predictions=csv(p/'evaluation'/f'{mid}_test_predictions.csv').set_index('observation_id')
                        actual=model.predict(x);target=predictions.loc[test.index,'raw_probability'].to_numpy(float)
                        error=float(np.max(np.abs(actual-target)))
                        np.testing.assert_allclose(actual,target,atol=1e-6,rtol=1e-6)
                        checks.append({'dataset':ds,'variant':variant,'scenario':label,'model':mid,'max_restore_error':error})
                    prv=m[m.partition.eq('private')]
                    used=pd.read_csv(p/'models'/'teacher_context_budgets.csv',dtype={'client_id':str})
                    context_files=sorted((p/'models'/'contexts').glob('*.csv'))
                    dist=read(p/'models'/'distillation_manifest.json');client_by_file={f'client_{i+1}.csv':r['client_id'] for i,r in enumerate(dist['local_teachers'])}
                    for path in context_files:
                        ctx=csv(path);pool=prv if path.name=='central.csv' else prv[prv.client_id.eq(client_by_file[path.name])]
                        assert set(ctx.patient_id)<=set(pool.patient_id)
                        counts=pool.groupby('patient_id').size();selected=ctx.groupby('patient_id').size()
                        assert selected.to_dict()==counts.loc[selected.index].to_dict(),'Context separated repeated stays'
                        role='central' if path.name=='central.csv' else 'local'
                        configured=used.loc[used.role.eq(role)]
                        if role=='local':configured=configured[configured.client_id.eq(client_by_file[path.name])]
                        assert len(ctx)<=int(configured.configured_cap.iloc[0]) and ctx.in_hospital_mortality.nunique()==2
                        budgets.append({'dataset':ds,'variant':variant,'scenario':label,'context':path.name,
                            'available_stays':len(pool),'available_patients':pool.patient_id.nunique(),'available_events':int(pool.in_hospital_mortality.sum()),
                            'used_stays':len(ctx),'used_patients':ctx.patient_id.nunique(),'used_events':int(ctx.in_hospital_mortality.sum())})
                for f in (base/'explanations').glob('bg*/*_shap.npz'):
                    residuals.append(residual(f,c))
                for scenario in (base/'context').iterdir():
                    if scenario.is_dir():
                        for f in (scenario/'explanations').glob('*_shap.npz'):residuals.append(residual(f,c))
                for path in (base/'orders').glob('*_order_*'):
                    if not path.is_dir():continue
                    with (path/'model.pkl').open('rb') as stream:model=pickle.load(stream)
                    predictions=csv(path/'test_predictions.csv');chosen=cohort.set_index('observation_id').loc[predictions.observation_id].head(4)
                    actual=model.predict(prep.transform(chosen));target=predictions.probability.iloc[:4].to_numpy(float)
                    np.testing.assert_allclose(actual,target,atol=1e-10)
                    checks.append({'dataset':ds,'variant':variant,'scenario':path.name,'model':model.model_id,
                        'max_restore_error':float(np.max(np.abs(actual-target)))})
                    fixed=csv(base/'orders'/'fixed_explained_patients.csv')
                    with np.load(path/'shap.npz',allow_pickle=False) as values:
                        assert values['patient_ids'].tolist()==fixed.patient_id.tolist()
                        xx=prep.transform(cohort.set_index('observation_id').loc[fixed.observation_id])
                        err=model.predict(xx)-float(values['expected_value'])-values['values'].sum(axis=1)
                        assert float(np.max(np.abs(err)))<=c['explanation']['additivity_tolerance']
    stamp=datetime.now().strftime('%Y-%m-%d_%H_%M_%S_')
    report={'state':'passed','run':str(run),'original_baseline_files_unchanged':original_verified,
        'previous_run_outputs_unchanged':len(previous_outputs),'current_output_hashes_verified':len(outputs),
        'restored_model_checks':checks,'context_group_budget_checks':budgets,'additivity_residual_distributions':residuals,
        'windows_original_preservation':preservation,
        'scope':'artifact integrity and predictor restoration; manuscript audit remains separate'}
    path=ROOT/'verification'/(stamp+'보완_독립_검증.json');write_json(path,report)
    write_json(ROOT/'verification'/'supplement_independent_index.json',{'report':str(path),'state':'passed','run':str(run)})
    print('PASSED',path,'restores',len(checks),'contexts',len(budgets),'SHAP matrices',len(residuals),flush=True)
    return path

def residual(path,c):
    model_id=path.name.removesuffix('_shap.npz');meta=read(path.parent/'explanation_manifest.json')
    probabilities=None
    for stats in path.parent.glob('pair*_statistics.json'):
        value=read(stats)
        if value['cl']==model_id or value['fl']==model_id:
            local=csv(stats.with_name(stats.name.replace('_statistics.json','_local.csv')))
            column='cl_probability' if value['cl']==model_id else 'fl_probability'
            probabilities=local[column].to_numpy(float);break
    assert probabilities is not None
    with np.load(path,allow_pickle=False) as values:
        err=probabilities-float(values['expected_value'])-values['values'].sum(axis=1)
    absolute=np.abs(err);assert float(absolute.max())<=c['explanation']['additivity_tolerance']
    return {'artifact':str(path),'model':model_id,'rows':len(err),'mean_absolute_residual':float(absolute.mean()),
        'maximum_absolute_residual':float(absolute.max()),'quantiles_0_50_95_100':np.quantile(absolute,[0,.5,.95,1]).tolist(),
        'violations':int((absolute>c['explanation']['additivity_tolerance']).sum())}

if __name__=='__main__':verify(Path(sys.argv[1]))
