"""공식 predictor registry와 중앙/연합 증류의 동일 student 대조."""
from dataclasses import dataclass
from pathlib import Path
import gc,json,pickle,hashlib
import numpy as np
import pandas as pd
from .features import names
from .io import save_frame,write_json,hash_obj,keys_hash,hash_file

@dataclass
class Predictor:
    model_id:str
    model:object
    architecture:str
    feature_names:list
    metadata:dict
    def predict(self,x):
        if isinstance(x,pd.DataFrame):
            if list(x.columns)!=self.feature_names:raise ValueError('Predictor feature order mismatch')
            x=x.to_numpy()
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=len(self.feature_names):raise ValueError('Predictor shape mismatch')
        if self.architecture=='xgboost_booster':
            import xgboost as xgb
            p=self.model.predict(xgb.DMatrix(x,feature_names=self.feature_names))
        elif self.architecture=='lightgbm_booster':p=self.model.predict(x)
        elif self.architecture=='distilled_xgboost':p=self.model.predict(x)
        else:
            idx=list(self.model.classes_).index(1)
            size=self.metadata.get('prediction_batch_size',256)
            chunks=[]
            import time
            started=time.perf_counter()
            from contextlib import nullcontext
            session=self.model.prediction_session() if hasattr(self.model,'prediction_session') else nullcontext()
            with session:
                for i in range(0,len(x),size):
                    chunks.append(self.model.predict_proba(x[i:i+size])[:,idx])
                    interval=max(1,4096//size)
                    if self.metadata.get('log_prediction_progress',False) and (i//size%interval==0 or i+size>=len(x)):
                        print('TEACHER BATCH COMPLETE',self.model_id,'rows',min(i+size,len(x)),'of',len(x),
                          'elapsed_seconds',round(time.perf_counter()-started,2),flush=True)
            p=np.concatenate(chunks) if chunks else np.array([])
        p=np.asarray(p,dtype=float).reshape(-1)
        if not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid probability output')
        return p

class PrivateMedian:
    def fit(self,x,private_ids):
        self.keep=[n for n in x.columns if x[n].notna().any()]
        if not self.keep:raise ValueError('No observed private training predictors')
        self.dropped=[n for n in x.columns if n not in self.keep]
        self.median=x[self.keep].median();self.fit_ids_hash=keys_hash(private_ids)
        return self
    def transform(self,x):
        out=x[self.keep].fillna(self.median).astype(float)
        if not np.isfinite(out.to_numpy()).all():raise ValueError('Preprocessing finite check failed')
        return out
    def manifest(self):
        return {'method':'pooled_private_median_no_scaling','fit_ids_hash':self.fit_ids_hash,
                'dropped_all_missing_features':self.dropped,'feature_order':self.keep,
                'median':self.median.to_dict(),'privacy_limitation':'Simulation uses pooled private training statistics; no privacy-preserving statistics protocol implemented.'}

def context(frame,x,cap,seed):
    rng=np.random.default_rng(seed)
    groups=frame.groupby('patient_id').in_hospital_mortality.max()
    ordered=[]
    for label in [0,1]:
        ids=groups[groups.eq(label)].index.to_numpy();rng.shuffle(ids)
        ordered.append(list(ids))
    chosen=[];size=0
    # First reserve support in both classes, then randomize all remaining groups.
    required=[ids.pop(0) for ids in ordered if ids]
    candidates=required+list(rng.permutation(ordered[0]+ordered[1]))
    for pid in candidates:
        ix=frame.index[frame.patient_id.eq(pid)].tolist()
        if size+len(ix)<=cap:chosen.extend(ix);size+=len(ix)
    if not chosen:raise ValueError('Teacher context cap cannot contain one complete patient group')
    selected=frame.loc[chosen]
    if selected.in_hospital_mortality.nunique()!=2:raise ValueError('Teacher context lacks both outcomes')
    return x.loc[chosen],selected.in_hospital_mortality.to_numpy(dtype=int),selected

def teacher(config,seed):
    if config['teacher_backend']=='fixture_logistic':
        if config['purpose']=='research':raise ValueError('Fixture teacher prohibited in research')
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(),LogisticRegression(max_iter=100,random_state=seed))
    import os
    from .io import ROOT
    os.environ['TABPFN_MODEL_CACHE_DIR']=str(ROOT/'checkpoints')
    from tabpfn import TabPFNClassifier
    fit_mode=config['training'].get('teacher_fit_mode','fit_preprocessors')
    if fit_mode=='fit_with_cache':
        from .teacher_cache import CachedTabPFNClassifier
        TabPFNClassifier=CachedTabPFNClassifier
    import torch
    precision=config['training']['teacher_precision']
    if precision not in ('float32','autocast'):raise ValueError('Unsupported teacher precision')
    if precision=='autocast' and not str(config['training']['teacher_device']).startswith('cuda'):
        raise ValueError('Mixed precision is verified only for NVIDIA CUDA; no implicit CPU fallback')
    model=TabPFNClassifier(device=config['training']['teacher_device'],
            fit_mode=fit_mode,
            model_path=str(ROOT/'checkpoints'/'tabpfn-v2-classifier.ckpt'),
            inference_precision=torch.float32 if precision=='float32' else 'autocast',
            memory_saving_mode=config['training'].get('teacher_memory_saving_mode','auto'),
            inference_config={'FINGERPRINT_FEATURE':config['training']['teacher_fingerprint_feature']},
            n_estimators=config['training']['teacher_ensembles'],random_state=seed,
            ignore_pretraining_limits=True,n_jobs=config['training']['threads'])
    model.expanded_kv_attention_=config['training'].get('teacher_expanded_kv_attention',False)
    model.query_memory_saving_mode_=config['training'].get('teacher_query_memory_saving_mode',True)
    return model

def _params(kind,c,seed):
    t=c['training']
    if kind=='xgboost':return {'objective':'binary:logistic','eval_metric':'auc','eta':t['learning_rate'],
      'max_depth':t['max_depth'],'subsample':1.0,'colsample_bytree':1.0,'lambda':1.0,'alpha':0.0,
      'tree_method':'hist','device':t['device'],'seed':seed,'nthread':t['threads'],'base_score':0.5}
    return {'objective':'binary','metric':'auc','learning_rate':t['learning_rate'],
       'num_leaves':t['num_leaves'],'max_depth':t['max_depth'],'min_data_in_leaf':10,
       'feature_fraction':1.0,'bagging_fraction':1.0,'lambda_l2':1.0,'lambda_l1':0.0,
       'seed':seed,'num_threads':t['threads'],'deterministic':True,'force_col_wise':True,
       'boost_from_average':False,'verbosity':-1}

def _booster(kind,x,y,params,rounds,previous=None):
    if kind=='xgboost':
        import xgboost as xgb
        return xgb.train(params,xgb.DMatrix(x,label=y,feature_names=list(x.columns)),num_boost_round=rounds,xgb_model=previous)
    import lightgbm as lgb
    return lgb.train(params,lgb.Dataset(x,label=y,free_raw_data=False),num_boost_round=rounds,
                     init_model=previous,keep_training_booster=True)

def trees(kind,model):
    return model.num_boosted_rounds() if kind=='xgboost' else model.num_trees()

def model_hash(kind,model):
    if model is None:return None
    data=bytes(model.save_raw(raw_format='ubj')) if kind=='xgboost' else model.model_to_string().encode('utf-8')
    return hashlib.sha256(data).hexdigest()

def train(frame,manifest,config,seed,out,order=None):
    from .splits import validate
    from .io import job
    validate(manifest)
    if frame.observation_id.duplicated().any():raise ValueError('Duplicate cohort observation alignment')
    if set(frame.observation_id)!=set(manifest.observation_id):raise ValueError('Cohort/manifest observation alignment mismatch')
    left=frame.set_index('observation_id').loc[manifest.observation_id]
    if list(left.patient_id.astype(str))!=list(manifest.patient_id.astype(str)):raise ValueError('Patient metadata alignment mismatch')
    with job(out/'training_status.json','train'):
        return _train(frame,manifest,config,seed,out,order)

def _train(frame,manifest,config,seed,out,order=None):
    out.mkdir(parents=True,exist_ok=True)
    aligned=frame.set_index('observation_id',drop=False).loc[manifest.observation_id].copy()
    aligned.index=manifest.index
    aligned['partition']=manifest.partition.to_numpy();aligned['client_id']=manifest.client_id.to_numpy()
    prv=aligned[aligned.partition.eq('private')];pub=aligned[aligned.partition.eq('dpub')]
    x=aligned[names()]
    prep=PrivateMedian().fit(x.loc[prv.index],prv.patient_id)
    xt=prep.transform(x)
    from .evaluation import distributions
    transformed=aligned.copy()
    for name in prep.keep:transformed[name]=xt[name]
    distributions(transformed,manifest,prep.keep,out/'preprocessed_distributions')
    write_json(out/'preprocessing.json',prep.manifest())
    with (out/'preprocessor.pkl').open('wb') as f:pickle.dump(prep,f)
    models={};ledger=[];client_ids=sorted(prv.client_id.unique())
    model_states={model_id:'pending' for model_id in ['lightgbm_cl','lightgbm_fl','xgboost_cl','xgboost_fl','tabpfn_cl','xgb_distilled_cl','xgb_feddf_fl']}
    def mark(model_id,state):
        model_states[model_id]=state;write_json(out/'model_states.json',model_states)
    write_json(out/'model_states.json',model_states)
    schedule=client_ids if order is None else list(order)
    if sorted(schedule)!=client_ids:raise ValueError('Order must contain each client exactly once')
    t=config['training'];budget=len(client_ids)*t['rounds']*t['trees_per_update']
    private_keys=set(prv.observation_id)
    assert set(manifest.loc[manifest.partition.eq('private'),'observation_id'])==private_keys
    assert private_keys.isdisjoint(pub.observation_id)
    for kind in ['lightgbm','xgboost']:
        mark(kind+'_cl','running')
        params=_params(kind,config,seed)
        central=_booster(kind,xt.loc[prv.index],prv.in_hospital_mortality,params,budget)
        meta={'algorithm':kind,'mode':'centralized','params':params,'requested_trees':budget,
              'actual_trees':trees(kind,central),'private_ids_hash':keys_hash(private_keys)}
        models[kind+'_cl']=Predictor(kind+'_cl',central,kind+'_booster',prep.keep,meta)
        mark(kind+'_cl','succeeded');mark(kind+'_fl','running')
        previous=None
        for rnd in range(t['rounds']):
            for client in schedule:
                g=prv[prv.client_id.eq(client)];before=trees(kind,previous) if previous is not None else 0
                previous_hash=model_hash(kind,previous)
                previous=_booster(kind,xt.loc[g.index],g.in_hospital_mortality,params,t['trees_per_update'],previous)
                after=trees(kind,previous)
                if not before<=after<=before+t['trees_per_update']:raise ValueError('Incorrect tree continuation budget')
                ledger.append({'model':kind+'_fl','round':rnd,'client':client,'before':before,'after':after,
                               'requested_update_trees':t['trees_per_update'],'actual_added':after-before,
                               'training_rows':len(g),'patient_ids_hash':keys_hash(g.patient_id),
                               'previous_model_hash':previous_hash,'updated_model_hash':model_hash(kind,previous),
                               'update_id':f'{kind}/round{rnd}/client{client}'})
        meta={'algorithm':kind,'mode':'cyclic','params':params,'requested_trees':budget,
              'actual_trees':trees(kind,previous),'order':schedule,'rounds':t['rounds'],
              'private_ids_hash':keys_hash(private_keys),
              'budget_limitations':'LightGBM can stop when no valid splits exist; actual trees reported, never silently equated with requested capacity.'}
        models[kind+'_fl']=Predictor(kind+'_fl',previous,kind+'_booster',prep.keep,meta)
        mark(kind+'_fl','succeeded')
    write_json(out/'update_ledger.json',ledger)
    # Same centralized teacher is used for direct CL and CL-distilled comparator.
    cap=t['teacher_context_cap'];cx,cy,ctx=context(prv,xt,cap,seed+10)
    mark('tabpfn_cl','running');central_teacher=teacher(config,seed);central_teacher.fit(cx.to_numpy(),cy)
    teacher_predictor=Predictor('tabpfn_cl',central_teacher,'tabpfn' if config['teacher_backend']=='tabpfn' else 'fixture_teacher',prep.keep,
          {'teacher_backend':config['teacher_backend'],'context_cap':cap,'context_patients':ctx.patient_id.nunique(),
           'context_rows':len(ctx),'context_hash':keys_hash(ctx.observation_id),'initialization_seed':seed,
           'prediction_batch_size':t['teacher_predict_batch_size'],'context_events':int(cy.sum()),
           'context_selection_seed':seed+10,'ignore_pretraining_limits':config['teacher_backend']=='tabpfn'})
    teacher_predictor.metadata.update(teacher_fit_mode=t.get('teacher_fit_mode','fit_preprocessors'),
        teacher_memory_saving_mode=t.get('teacher_memory_saving_mode','auto'),
        teacher_expanded_kv_attention=t.get('teacher_expanded_kv_attention',False),
        log_prediction_progress=True,
        cache_residency='scoped_predict_or_shap' if t.get('teacher_fit_mode')=='fit_with_cache' else 'none')
    models['tabpfn_cl']=teacher_predictor
    mark('tabpfn_cl','succeeded')
    contexts=out/'contexts';contexts.mkdir()
    save_frame(contexts/'central.csv',pd.concat([ctx[['observation_id','patient_id','in_hospital_mortality']],cx],axis=1))
    local_probs=[];teacher_manifest=[]
    for i,client in enumerate(client_ids):
        g=prv[prv.client_id.eq(client)];lx,ly,lc=context(g,xt,t.get('teacher_local_context_cap',cap),seed+20+i)
        local=teacher(config,seed+i+1);local.fit(lx.to_numpy(),ly)
        wrapper=Predictor(f'teacher_{client}',local,teacher_predictor.architecture,prep.keep,
          {'prediction_batch_size':t['teacher_predict_batch_size'],'log_prediction_progress':True})
        local_probs.append(wrapper.predict(xt.loc[pub.index]))
        save_frame(contexts/f'client_{i+1}.csv',pd.concat([lc[['observation_id','patient_id','in_hospital_mortality']],lx],axis=1))
        teacher_manifest.append({'client_id':client,'available_patients':g.patient_id.nunique(),'available_rows':len(g),
          'context_patients':lc.patient_id.nunique(),'context_rows':len(lc),'context_hash':keys_hash(lc.observation_id),
          'seed':seed+i+1,'context_selection_seed':seed+20+i,
          'configured_cap':t.get('teacher_local_context_cap',cap),'context_events':int(ly.sum())})
        del local,wrapper;gc.collect()
    local_probs=np.column_stack(local_probs)
    weights=np.ones(len(client_ids))/len(client_ids)
    if t['aggregation']=='sample_weighted':
        weights=np.asarray([len(prv[prv.client_id.eq(cl)]) for cl in client_ids],float);weights/=weights.sum()
    central_soft=teacher_predictor.predict(xt.loc[pub.index]);federated_soft=local_probs@weights
    soft=pd.DataFrame({'observation_id':pub.observation_id.to_numpy(),'central_soft_target':central_soft,'federated_soft_target':federated_soft})
    for i,cl in enumerate(client_ids):soft[f'teacher_{cl}']=local_probs[:,i]
    save_frame(out/'soft_targets.csv',soft)
    from xgboost import XGBRegressor
    for model_id,target in [('xgb_distilled_cl',central_soft),('xgb_feddf_fl',federated_soft)]:
        mark(model_id,'running')
        params={'objective':t['distillation_objective'],'n_estimators':t['student_trees'],
                'learning_rate':t['learning_rate'],'max_depth':t['max_depth'],'tree_method':'hist',
                'device':t['device'],'random_state':seed,'n_jobs':t['threads'],'base_score':0.5}
        student=XGBRegressor(**params).fit(xt.loc[pub.index].to_numpy(),target)
        models[model_id]=Predictor(model_id,student,'distilled_xgboost',prep.keep,
           {'final_architecture':'XGBoost reg:logistic student','params':params,'dpub_ids_hash':keys_hash(pub.observation_id),
            'target':'teacher_probability','teacher_backend':config['teacher_backend']})
        mark(model_id,'succeeded')
    write_json(out/'distillation_manifest.json',{'central_teacher':teacher_predictor.metadata,'local_teachers':teacher_manifest,
       'aggregation':t['aggregation'],'weights':weights,'dpub_ids_hash':keys_hash(pub.observation_id),
       'central_and_federated_student_params_equal':models['xgb_distilled_cl'].metadata['params']==models['xgb_feddf_fl'].metadata['params'],
       'dpub_label_training_access':False,'checkpoint':checkpoint_metadata(central_teacher),
       'soft_target_artifact_hash':hash_file(out/'soft_targets.csv'),
       'student_lineage':{'central':'contexts/central.csv -> central_soft_target -> xgb_distilled_cl',
          'federated':'contexts/client_*.csv -> teacher probabilities -> configured weighted mean -> xgb_feddf_fl'},
       'ignore_pretraining_limits':config['teacher_backend']=='tabpfn'})
    budget_rows=[{'role':'central','client_id':'pooled','available_rows':len(prv),
       'available_patients':prv.patient_id.nunique(),'context_rows':len(ctx),'context_patients':ctx.patient_id.nunique(),'configured_cap':cap}]
    budget_rows.extend([{'role':'local',**r} for r in teacher_manifest])
    save_frame(out/'teacher_context_budgets.csv',pd.DataFrame(budget_rows))
    write_json(out/'context_sensitivity_plan.json',{'candidate_caps':config['teacher_context_sensitivity_caps'],
       'executed_in_this_training_call':False,'execution_module':'revision/context_sensitivity.py',
       'primary_rule':'same per-teacher context cap; additional total-budget scenarios separately executed',
       'residual_confounding':'sum of local contexts can exceed centralized context; multiple local teachers differ from one pooled teacher',
       'alternative_rule':'prespecify total context budget B: central cap B, local cap floor(B/C); report realized complete-patient counts'})
    access=[{'actor':'client','private_raw_features':True,'private_labels':True,'dpub_raw_features':True,'dpub_labels_for_training':False,'test_labels':False},
       {'actor':'server_simulation','private_raw_features':'pooled preprocessing/context orchestration in this benchmark',
        'private_labels':'centralized comparator/context orchestrator only','dpub_raw_features':True,'dpub_labels_for_training':False,'test_labels':False},
       {'actor':'evaluator','private_raw_features':'background/context audit','private_labels':'audit only','dpub_raw_features':'audit only',
        'dpub_labels_for_training':False,'test_labels':True}]
    write_json(out/'threat_access_matrix.json',{'actors':access,'DP':False,'secure_aggregation':False,
       'interpretation':'controlled local simulation; not a privacy-preserving deployed protocol',
       'architecture':{'cyclic':'LightGBM/XGBoost model transferred with appended trees',
        'feddf':'local TabPFN probabilities -> equal mean -> global XGBoost reg:logistic student',
        'distilled_control':'central TabPFN probabilities -> same XGBoost reg:logistic student'}})
    for model_id,model in models.items():
        write_json(out/f'{model_id}_metadata.json',model.metadata)
        if model.architecture=='xgboost_booster':write_json(out/f'{model_id}_resolved.json',json.loads(model.model.save_config()))
        elif model.architecture=='distilled_xgboost':write_json(out/f'{model_id}_resolved.json',json.loads(model.model.get_booster().save_config()))
        elif model.architecture=='lightgbm_booster':write_json(out/f'{model_id}_resolved.json',model.model.params)
        if model.architecture not in ['tabpfn','fixture_teacher']:
            with (out/f'{model_id}.pkl').open('wb') as f:pickle.dump(model,f)
            # Verify serialized prediction before scientific evaluation.
            with (out/f'{model_id}.pkl').open('rb') as f:restored=pickle.load(f)
            np.testing.assert_allclose(restored.predict(xt.iloc[:3]),model.predict(xt.iloc[:3]),atol=1e-10)
    budget_comparison=[]
    for cl,fl,pair in PAIRS:
        aa,bb=models[cl],models[fl]
        budget_comparison.append({'cl':cl,'fl':fl,'comparison':pair,
          'private_patient_count':prv.patient_id.nunique(),'private_stay_count':len(prv),'dpub_stay_count':len(pub),
          'cl_requested_trees':aa.metadata.get('requested_trees',aa.metadata.get('params',{}).get('n_estimators')),
          'fl_requested_trees':bb.metadata.get('requested_trees',bb.metadata.get('params',{}).get('n_estimators')),
          'cl_actual_trees':aa.metadata.get('actual_trees',aa.model.get_booster().num_boosted_rounds() if aa.architecture=='distilled_xgboost' else None),
          'fl_actual_trees':bb.metadata.get('actual_trees',bb.model.get_booster().num_boosted_rounds() if bb.architecture=='distilled_xgboost' else None)})
    save_frame(out/'architecture_budget_comparison.csv',pd.DataFrame(budget_comparison))
    artifact_hashes={str(p.relative_to(out)):hash_file(p) for p in out.rglob('*') if p.is_file() and p.name!='training_status.json'}
    write_json(out/'artifact_hashes.json',artifact_hashes)
    return models,prep,xt,aligned

def checkpoint_metadata(teacher_model):
    from tabpfn import TabPFNClassifier
    if not isinstance(teacher_model,TabPFNClassifier):return {'type':'fixture_only','not_research':True}
    import os,torch
    found=[]
    from .io import ROOT
    roots=[ROOT/'checkpoints']
    for root in roots:
        if root.exists():
            for p in root.rglob('*.ckpt'):
                found.append({'path':str(p),'sha256':hash_file(p),'bytes':p.stat().st_size})
    # model_path='auto' checkpoints may use model cache outside these roots; surface absence, never fabricate hash.
    used=Path(teacher_model.model_path)
    return {'requested_model_path':str(teacher_model.model_path),'cached_checkpoints':found,
            'numerical_precision':getattr(teacher_model,'precision_metadata_',{'requested':str(teacher_model.inference_precision)}),
            'used_checkpoint_sha256':hash_file(used) if used.is_file() else None,
            'checkpoint_hash_status':'verified_cached_candidates' if found else 'unresolved_location',
            'fit_reconstruction':'saved context CSV, preprocessing manifest, seed and pinned checkpoint/package required'}

PAIRS=[('lightgbm_cl','lightgbm_fl','same_architecture'),('xgboost_cl','xgboost_fl','same_architecture'),
       ('xgb_distilled_cl','xgb_feddf_fl','same_student_architecture'),
       ('tabpfn_cl','xgb_feddf_fl','cross_architecture_secondary')]

def restore(out,config,seed):
    """Restore tree/student objects; rehydrate teacher from the exact saved context."""
    hashes=json.loads((out/'artifact_hashes.json').read_text(encoding='utf-8'))
    for name,digest in hashes.items():
        p=out/name
        if not p.is_file() or hash_file(p)!=digest:raise ValueError(f'Model/context artifact hash mismatch: {name}')
    with (out/'preprocessor.pkl').open('rb') as f:prep=pickle.load(f)
    models={}
    for model_id in ['lightgbm_cl','lightgbm_fl','xgboost_cl','xgboost_fl','xgb_distilled_cl','xgb_feddf_fl']:
        with (out/f'{model_id}.pkl').open('rb') as f:models[model_id]=pickle.load(f)
    md=json.loads((out/'distillation_manifest.json').read_text(encoding='utf-8'))
    if config['teacher_backend']=='tabpfn':
        ck=Path(md['checkpoint']['requested_model_path'])
        if not ck.is_file() or hash_file(ck)!=md['checkpoint']['used_checkpoint_sha256']:raise ValueError('Teacher checkpoint differs from training artifact')
    ctx=pd.read_csv(out/'contexts'/'central.csv',dtype={'patient_id':str,'observation_id':str},float_precision='round_trip')
    central=teacher(config,seed);central.fit(ctx[prep.keep].to_numpy(),ctx.in_hospital_mortality.to_numpy())
    models['tabpfn_cl']=Predictor('tabpfn_cl',central,'tabpfn' if config['teacher_backend']=='tabpfn' else 'fixture_teacher',prep.keep,md['central_teacher'])
    return models,prep

def train_order(kind,xt,aligned,config,seed,order,out):
    """Only cyclic tree updates change; no teacher retraining or new partition."""
    out.mkdir(parents=True,exist_ok=False)
    prv=aligned[aligned.partition.eq('private')]
    clients=sorted(prv.client_id.unique())
    if sorted(order)!=clients:raise ValueError('Client-order permutation mismatch')
    params=_params(kind,config,seed);model=None;ledger=[]
    for rnd in range(config['training']['rounds']):
        for client in order:
            g=prv[prv.client_id.eq(client)];before=trees(kind,model) if model is not None else 0
            previous_hash=model_hash(kind,model)
            model=_booster(kind,xt.loc[g.index],g.in_hospital_mortality,params,config['training']['trees_per_update'],model)
            after=trees(kind,model)
            if not before<=after<=before+config['training']['trees_per_update']:raise ValueError('Order update budget violation')
            ledger.append({'round':rnd,'client':client,'before':before,'after':after,'patients_hash':keys_hash(g.patient_id),
                'previous_model_hash':previous_hash,'updated_model_hash':model_hash(kind,model)})
    wrapper=Predictor(kind+'_fl',model,kind+'_booster',list(xt.columns),{'order':order,'actual_trees':trees(kind,model),'params':params})
    with (out/'model.pkl').open('wb') as f:pickle.dump(wrapper,f)
    write_json(out/'update_ledger.json',ledger);write_json(out/'metadata.json',wrapper.metadata)
    return wrapper
