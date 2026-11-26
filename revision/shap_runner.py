"""라이브러리 SHAP 사용. 공통 환자/background, 확률 척도 및 가산성 검증."""
from itertools import product
import warnings
import time
import numpy as np
import pandas as pd
from .io import save_frame,write_json,keys_hash,hash_frame,hash_obj,code_files
from .explanation_metrics import ranking,compare
from .resampling import paired_explanation,permutation_null
from .models import PAIRS
from .features import dictionary

def patient_sample(frame,count,seed):
    ids=np.asarray(sorted(frame.patient_id.unique()))
    if len(ids)<count:raise ValueError(f'Requested {count} patients; only {len(ids)} available')
    ids=np.random.default_rng(seed).permutation(ids)[:count]
    # One deterministic observation per selected patient; no padding or replacement.
    return pd.concat([frame[frame.patient_id.eq(pid)].sort_values('observation_id').head(1) for pid in ids])

def normalize_values(values,n,p):
    if isinstance(values,list):
        if len(values) not in [1,2]:raise ValueError('Unexpected SHAP output class count for binary mortality task')
        values=values[1] if len(values)==2 else values[0]
    v=np.asarray(values,float)
    if v.ndim==3 and v.shape[-1]==2:v=v[:,:,1]
    elif v.ndim==3 and v.shape[-1]==1:v=v[:,:,0]
    if v.shape!=(n,p) or not np.isfinite(v).all():raise ValueError(f'Invalid SHAP shape/values: {v.shape}; expected {(n,p)}')
    return v

def prepare_explainer(model,background):
    """Reuse only within one immutable model/background session; patient RNG stays explicit."""
    import shap
    if model.architecture=='xgboost_booster':return None
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=FutureWarning,module=r'sklearn\..*')
        return shap.KernelExplainer(model.predict,background.to_numpy(),link='identity')

def explain(model,background,explained,c,seed,prepared=None):
    from contextlib import nullcontext
    session=model.model.prediction_session() if hasattr(model.model,'prediction_session') else nullcontext()
    print('SHAP MODEL START',model.model_id,'background',len(background),'patients',len(explained),'seed',seed,flush=True)
    with session:
        result=_explain(model,background,explained,c,seed,prepared=prepared)
    print('SHAP MODEL COMPLETE',model.model_id,'elapsed_seconds',round(result[1]['elapsed_seconds'],2),flush=True)
    return result

def _explain(model,background,explained,c,seed,prepared=None):
    import shap
    started=time.perf_counter()
    np.random.seed(seed) # KernelExplainer 0.49 uses NumPy legacy RNG internally.
    backend='kernel';reason=None
    if model.architecture=='xgboost_booster':
        # XGBoost DMatrix routes float32 features. TreeSHAP must use the same
        # representable values for BOTH background and explained observations.
        tree_dtype=np.float32 if model.architecture=='xgboost_booster' else np.float64
        tree_background=background.to_numpy(dtype=tree_dtype)
        tree_explained=explained.to_numpy(dtype=tree_dtype)
        masker=shap.maskers.Independent(tree_background,max_samples=len(tree_background))
        if not np.array_equal(masker.data,tree_background):raise ValueError("TreeSHAP background silently changed")
        explainer=shap.TreeExplainer(model.model,data=masker,
          feature_perturbation='interventional',model_output='probability',feature_names=list(background.columns))
        v=explainer.shap_values(tree_explained,check_additivity=False);backend='tree'
    else:
        # Official KernelExplainer explains the unchanged public probability interface.
        # LightGBM TreeSHAP 0.49.1 interventional traversal stores float32 thresholds;
        # rounding native float64 LightGBM thresholds can explain a different function.
        # Use Kernel for BOTH LightGBM comparators, with unchanged masks/background budgets.
        reason=('LightGBM native float64 probability interface; avoid interventional TreeSHAP threshold rounding'
                if model.architecture=='lightgbm_booster' else
                'Probability interface for TabPFN/fixture teacher and reg:logistic student')
        if prepared is not None:
            if getattr(prepared.model.f,'__self__',None) is not model or not np.array_equal(prepared.data.data,background.to_numpy()):
                raise ValueError('SHAP explainer reuse requires the identical model and background')
        explainer=prepared if prepared is not None else prepare_explainer(model,background)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',category=UserWarning)
            v=explainer.shap_values(explained.to_numpy(),nsamples=c['explanation']['kernel_nsamples'],
                                   l1_reg=0.0,silent=True)
    v=normalize_values(v,len(explained),len(explained.columns))
    expected=np.asarray(explainer.expected_value,float).reshape(-1)
    if len(expected) not in [1,2]:raise ValueError('Unexpected SHAP expected-value class count')
    expected=float(expected[1] if len(expected)==2 else expected[0])
    predictions=model.predict(explained)
    residual=predictions-expected-v.sum(axis=1)
    maximum=float(np.max(np.abs(residual)))
    if maximum>c['explanation']['additivity_tolerance']:raise ValueError(f'{model.model_id}: SHAP additivity failure {maximum}')
    return v,{'algorithm':backend,'reason':reason,'expected_probability':expected,
       'explanation_input_dtype':np.dtype(tree_dtype).name if backend=='tree' else 'float64',
       'positive_class':1,'output':'probability','link':'identity','feature_perturbation':'interventional',
       'seed':seed,'kernel_nsamples':c['explanation']['kernel_nsamples'] if backend=='kernel' else None,
       'elapsed_seconds':time.perf_counter()-started,
       'kernel_l1_reg':0.0 if backend=='kernel' else None,'maximum_additivity_residual':maximum,
       'effective_background_rows':len(explainer.data) if backend=='tree' else len(background),
       'effective_background_hash':hash_obj(explainer.data) if backend=='tree' else hash_obj(background.to_numpy()),
       'background_rows':len(background),'explained_rows':len(explained),'feature_order':list(background.columns)}

def figures(values,x,names,out,model_id):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import shap
    shap.summary_plot(values,x.to_numpy(),feature_names=names,show=False,max_display=min(20,len(names)))
    plt.title(f'{model_id}: mortality probability SHAP; n={len(x)}')
    plt.gcf().set_size_inches(9,7);plt.tight_layout();plt.savefig(out/f'{model_id}_beeswarm.png',dpi=160,bbox_inches='tight');plt.close('all')
    r=ranking(values,names).sort_values('mean_absolute_shap').tail(20)
    fig,ax=plt.subplots(figsize=(9,7));ax.barh(r.feature_id,r.mean_absolute_shap)
    ax.set_xlabel('Mean absolute SHAP (mortality probability)');ax.set_title(f'{model_id}; n={len(x)}');fig.tight_layout()
    fig.savefig(out/f'{model_id}_importance.png',dpi=160,bbox_inches='tight');plt.close(fig)

def evaluate_setting(models,xt,aligned,c,bg_n,patient_n,seed,out,plots=False,computed=None):
    out.mkdir(parents=True,exist_ok=False)
    bg=patient_sample(aligned[aligned.partition.eq('private')],bg_n,seed)
    patients=patient_sample(aligned[aligned.partition.eq('test')],patient_n,seed+100)
    bx,ex=xt.loc[bg.index],xt.loc[patients.index]
    assert set(bg.patient_id).isdisjoint(patients.patient_id)
    save_frame(out/'background_manifest.csv',bg[['observation_id','patient_id','partition']])
    save_frame(out/'explained_manifest.csv',patients[['observation_id','patient_id','in_hospital_mortality','partition']])
    save_frame(out/'background_input.csv',pd.concat([bg[['observation_id']],bx],axis=1))
    save_frame(out/'explained_input.csv',pd.concat([patients[['observation_id']],ex],axis=1))
    values={};meta={}
    for model_id,model in models.items():
        if computed is None:
            v,m=explain(model,bx,ex,c,seed)
        else:
            item=computed[model_id]
            if item['background_hash']!=hash_frame(bx):raise ValueError('Within-run SHAP background mismatch')
            if item['observation_ids'][:patient_n]!=patients.observation_id.tolist():raise ValueError('Within-run SHAP prefix mismatch')
            if item['input_hashes'][:patient_n]!=[hash_frame(ex.iloc[[i]]) for i in range(len(ex))]:raise ValueError('Within-run SHAP prefix features mismatch')
            v=item['values'][:patient_n].copy();m=dict(item['metadata'])
            residual=model.predict(ex)-m['expected_probability']-v.sum(axis=1)
            maximum=float(np.max(np.abs(residual)))
            if maximum>c['explanation']['additivity_tolerance']:raise ValueError('Reused prefix additivity failure')
            m.update(explained_rows=patient_n,computed_explained_rows=len(item['values']),
                maximum_additivity_residual=maximum,reused_within_same_run=True,
                computation_key=item['computation_key'],elapsed_seconds=None)
        values[model_id]=v;meta[model_id]=m
        np.savez_compressed(out/f'{model_id}_shap.npz',values=v,feature_names=np.array(model.feature_names),
           patient_ids=patients.patient_id.to_numpy(dtype=str),observation_ids=patients.observation_id.to_numpy(dtype=str),expected_value=m['expected_probability'])
        ranked=ranking(v,model.feature_names)
        defined=pd.DataFrame(dictionary(aligned.dataset.iloc[0]))
        ranked=ranked.merge(defined,on='feature_id',how='left',validate='one_to_one')
        save_frame(out/f'{model_id}_ranking.csv',ranked)
        top=[]
        ordered=ranked.sort_values(['mean_absolute_shap','feature_id'],ascending=[False,True])
        for k in c['explanation']['top_k']:
            if k>len(ordered):continue
            cutoff=ordered.iloc[k-1].mean_absolute_shap
            fixed=set(ordered.head(k).feature_id)
            block=ordered[ordered.mean_absolute_shap>=cutoff].copy();block['k']=k
            block['fixed_k_selected']=block.feature_id.isin(fixed);top.append(block)
        if top:save_frame(out/f'{model_id}_top_k.csv',pd.concat(top,ignore_index=True))
        if plots:figures(v,ex,model.feature_names,out,model_id)
    pair_rows=[]
    for pair_index,(a,b,comparison) in enumerate(PAIRS,1):
        if a not in models or b not in models:continue
        point,local=compare(values[a],values[b],list(ex.columns),c)
        local.insert(0,'observation_id',patients.observation_id.to_numpy());local.insert(1,'patient_id',patients.patient_id.to_numpy())
        local['cl_probability']=models[a].predict(ex);local['fl_probability']=models[b].predict(ex)
        threshold=c['training']['validation_threshold']
        local['risk_definition']=f'fixed uncalibrated probability >= {threshold}'
        local['cl_high_risk']=local.cl_probability>=threshold;local['fl_high_risk']=local.fl_probability>=threshold
        local['high_risk']=local.cl_high_risk|local.fl_high_risk
        high=local.high_risk.to_numpy()
        both=local.cl_high_risk & local.fl_high_risk
        highrisk={'selected_patients':int(high.sum()),'definition':f'either paired uncalibrated probability >= {threshold}',
          'cl_high_risk_patients':int(local.cl_high_risk.sum()),'fl_high_risk_patients':int(local.fl_high_risk.sum()),
          'intersection_patients':int(both.sum()),'union_patients':int(high.sum()),
          'selection_jaccard':float(both.sum()/high.sum()) if high.any() else None,
          'local_metric_means':local.loc[high].select_dtypes('number').mean().to_dict() if high.any() else None,
          'status':'estimated' if high.any() else 'undefined_no_high_risk_predictions'}
        if high.sum()>=2:
            highrisk['bootstrap']=paired_explanation(values[a][high],values[b][high],list(ex.columns),patients.patient_id.to_numpy()[high],patients.in_hospital_mortality.to_numpy()[high],c)
        save_frame(out/f'pair{pair_index}_local.csv',local)
        ci=paired_explanation(values[a],values[b],list(ex.columns),patients.patient_id,patients.in_hospital_mortality,c)
        null=permutation_null(values[a],values[b],c)
        write_json(out/f'pair{pair_index}_statistics.json',{'cl':a,'fl':b,'point':point,'bootstrap':ci,'permutation':null,'high_risk':highrisk,
           'comparison':comparison,'interpretation':'attribution agreement, not causal decision logic, safety, privacy or clinical utility',
           'multiplicity':'exploratory; no threshold-based confirmatory acceptance or universal SRCC categories'})
        pair_rows.append({'cl':a,'fl':b,'comparison':comparison,'background_patients':bg_n,
                         'explained_patients':patient_n,'explanation_seed':seed,**point})
    write_json(out/'explanation_manifest.json',{'models':meta,'background_ids_hash':keys_hash(bg.observation_id),
      'explained_ids_hash':keys_hash(patients.observation_id),'label_access':'test labels used only in evaluation/bootstrap stratification',
      'nested_selection':'same ordered patient permutation; smaller sizes are prefixes',
      'ties':'average ranks; fixed top-k feature-ID tie-break plus tie-inclusive Jaccard',
      'weighted_tau':'scipy.stats.weightedtau rank=True additive=True; hyperbolic weigher default'})
    save_frame(out/'pair_points.csv',pd.DataFrame(pair_rows));return pair_rows

def run_grid(models,xt,aligned,c,out,training_seed=None):
    from .analysis_design import targeted,settings,model_ids
    training_seed=c['training']['seeds'][0] if training_seed is None else training_seed
    models={k:v for k,v in models.items() if k in model_ids(c,training_seed)}
    e=c['explanation'];rows=[];cases=settings(c,training_seed);computed={}
    if targeted(c):
        # No previous-run cache is read. Compute maximum nested patient set once per fixed background/seed.
        for bg,seed in dict.fromkeys((b,s) for b,n,s in cases):
            maximum=max(n for b,n,s in cases if b==bg and s==seed)
            background=patient_sample(aligned[aligned.partition.eq('private')],bg,seed)
            patients=patient_sample(aligned[aligned.partition.eq('test')],maximum,seed+100)
            bx,ex=xt.loc[background.index],xt.loc[patients.index];group={}
            directory=out/'_computed'/f'bg{bg}_n{maximum}_s{seed}';directory.mkdir(parents=True,exist_ok=False)
            save_frame(directory/'background_input.csv',pd.concat([background[['observation_id','patient_id']],bx],axis=1))
            save_frame(directory/'explained_input.csv',pd.concat([patients[['observation_id','patient_id']],ex],axis=1))
            key=hash_obj({'code_hash':hash_obj(code_files()),'config_hash':hash_obj(c),
                'training_seed':training_seed,'background_hash':hash_frame(bx),'input_hash':hash_frame(ex),
                'model_metadata':{mid:model.metadata for mid,model in models.items()},'shap_seed':seed})
            for mid,model in models.items():
                v,m=explain(model,bx,ex,c,seed)
                group[mid]={'values':v,'metadata':m,'background_hash':hash_frame(bx),
                    'observation_ids':patients.observation_id.tolist(),
                    'input_hashes':[hash_frame(ex.iloc[[i]]) for i in range(len(ex))],'computation_key':key}
                np.savez_compressed(directory/f'{mid}_shap.npz',values=v,expected_value=m['expected_probability'])
            write_json(directory/'manifest.json',{'computation_key':key,'models':{mid:x['metadata'] for mid,x in group.items()},
                'maximum_explained_patients':maximum,'reuse_scope':'same live models, data, background and SHAP seed in this new run only'})
            computed[(bg,seed)]=group
    for bg,n,seed in cases:
        primary=(bg==e['primary_background'] and n==e['primary_patients'] and seed==e['seeds'][0])
        rows.extend(evaluate_setting(models,xt,aligned,c,bg,n,seed,out/f'bg{bg}_n{n}_s{seed}',primary,computed.get((bg,seed))))
    save_frame(out/'sensitivity_grid.csv',pd.DataFrame(rows))
    pair_count=sum(a in models and b in models for a,b,_ in PAIRS)
    write_json(out/'grid_status.json',{'state':'complete','expected_settings':len(cases),'planned_settings':cases,
                'completed_settings':len(rows)//pair_count,'models':list(models),'training_seed':training_seed,
                'design':'one_factor_at_a_time' if targeted(c) else 'full_grid','research':c['purpose']=='research'})
    return pd.DataFrame(rows)
