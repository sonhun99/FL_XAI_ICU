"""Small resumable scientific jobs. Existing feature/model/metric definitions reused."""
from copy import deepcopy
from contextlib import nullcontext
import gc, json, pickle
import numpy as np
import pandas as pd
from .io import hash_obj,hash_frame,keys_hash,save_frame,write_json
from .models import Predictor,PrivateMedian,context,teacher,_params,_booster,trees,model_hash,PAIRS
from .features import names,dictionary
from .metrics import predictive,fit_calibrator,calibrated,reliability,calibration_diagnostics
from .task_store import Store

# At most one CPU-resident teacher per worker. GPU residency remains scoped.
_teacher_worker_cache={}

def subjob(store,parent,kind,params,compute):
    return store.get({'parent':parent,'kind':kind,'params':params},compute)

def load_model(result,c):
    if 'predictor' in result:return result['predictor']
    info=result['teacher']
    cache_key=hash_obj({'teacher':info,'training':c['training'],'backend':c['teacher_backend']}) if c['teacher_backend']=='tabpfn' else None
    if cache_key in _teacher_worker_cache:return _teacher_worker_cache[cache_key]
    if cache_key is not None:
        _teacher_worker_cache.clear();gc.collect()
    m=teacher(c,info['init_seed']);m.fit(info['x'],info['y'])
    if c['teacher_backend']=='tabpfn' and 'actual_precision' in info['metadata']:
        if info['metadata']['actual_precision']!=getattr(m,'precision_metadata_',None):
            raise ValueError('Restored teacher numerical precision differs from saved predictions')
    predictor=Predictor('tabpfn_cl' if info['index']==0 else f'teacher_{info["index"]}',m,
        'tabpfn' if c['teacher_backend']=='tabpfn' else 'fixture_teacher',info['features'],info['metadata'])
    if cache_key is not None:_teacher_worker_cache[cache_key]=predictor
    return predictor

def prediction(model,x,store,parent,label,chunk):
    parts=[]
    session=model.model.prediction_session() if hasattr(model.model,'prediction_session') else nullcontext()
    with session:
        for start in range(0,len(x),chunk):
            xx=x.iloc[start:start+chunk]
            parts.append(subjob(store,parent,'prediction',{'label':label,'start':start,'x_hash':hash_frame(xx)},lambda out:model.predict(xx)))
    return np.concatenate(parts) if parts else np.array([])

def evaluate_prediction(vp,tp,prep,c,store,parent):
    a=prep['aligned'];val=a[a.partition.eq('validation')];test=a[a.partition.eq('test')]
    cal=subjob(store,parent,'platt',{'validation_hash':hash_obj([vp,val.in_hospital_mortality.to_numpy()])},
               lambda out:fit_calibrator(val.in_hospital_mortality.to_numpy(),vp))
    cp=calibrated(cal,tp);rows=[];bins=[];diagnostics={}
    for kind,p in [('raw',tp),('validation_calibrated',cp)]:
        rows.append({'probability':kind,**predictive(test.in_hospital_mortality,p,c['training']['validation_threshold'])})
        bins.extend([{'probability':kind,**r} for r in reliability(test.in_hospital_mortality,p,c['statistics']['calibration_bins'])])
        diagnostics[kind]=calibration_diagnostics(test.in_hospital_mortality,p)
    return {'validation':vp,'raw':tp,'validation_calibrated':cp,'calibrator':cal,'points':rows,'bins':bins,'diagnostics':diagnostics}

def perform(node,dep,c,store,out):
    p=node['params'];key=node['key'];kind=node['kind']
    if kind in ['risk_select','risk_analysis']:
        from .additional_tasks import perform_additional
        return perform_additional(node,dep,c,store,out)
    if kind in ['risk_shap','risk_shard','shap_shard']:return shap_task(node,dep,c,store,out)
    if kind=='cohort':
        ds=p['dataset']
        if c['source']=='fixture':
            from .fixture import make
            raw=make(ds,c['fixture_patients'])
        else:
            from .csv_input import load_csv
            raw=load_csv(ds,c,None)
        from .cohort import prepare
        frame=prepare(raw,ds,c,out)
        if c['source']!='fixture':
            meta=json.loads((__import__('pathlib').Path(c['csv_bundle'])/'bundle_manifest.json').read_text(encoding='utf-8'))
            if hash_frame(frame)!=meta['datasets'][ds]['cohort_hash']:raise ValueError('Rebuilt cohort mismatch')
        return {'frame':frame,'dataset':ds,'hash':hash_frame(frame)}
    if kind=='prepare':
        from .splits import partition,validate
        from .evaluation import distributions
        frame=dep[0]['frame'];manifest=partition(frame,c,p['seed'],out);validate(manifest)
        distributions(frame,manifest,names(),out)
        a=frame.set_index('observation_id',drop=False).loc[manifest.observation_id].copy();a.index=manifest.index
        a['partition']=manifest.partition.to_numpy();a['client_id']=manifest.client_id.to_numpy()
        private=a[a.partition.eq('private')];prep=PrivateMedian().fit(a[names()].loc[private.index],private.patient_id)
        xt=prep.transform(a[names()]);transformed=a.copy()
        for name in prep.keep:transformed[name]=xt[name]
        distributions(transformed,manifest,prep.keep,out/'preprocessed_distributions')
        write_json(out/'preprocessing.json',prep.manifest())
        return {'aligned':a,'xt':xt,'preprocessor':prep,'manifest':manifest,'seed':p['seed'],'dataset':dep[0]['dataset']}
    if kind=='tree':
        pr=dep[0];a=pr['aligned'];xt=pr['xt'];private=a[a.partition.eq('private')]
        mid=p['model_id'];algorithm=mid.split('_')[0];params=_params(algorithm,c,p['seed'])
        ids=sorted(private.client_id.unique());schedule=[ids[int(i)-1] for i in p['order']]
        previous=None;ledger=[];budget=len(ids)*c['training']['rounds']*c['training']['trees_per_update']
        if mid.endswith('_cl'):
            updates=[(None,None,private,budget)]
        else:updates=[(rnd,client,private[private.client_id.eq(client)],c['training']['trees_per_update']) for rnd in range(c['training']['rounds']) for client in schedule]
        # Central model checkpoints are one complete fit; cyclic checkpoints each client update.
        for i,(rnd,client,g,number) in enumerate(updates):
            before=trees(algorithm,previous) if previous is not None else 0
            prev_hash=model_hash(algorithm,previous)
            result=subjob(store,key,'tree_update',{'i':i,'previous_hash':prev_hash},lambda dest:{'model':_booster(algorithm,xt.loc[g.index],g.in_hospital_mortality,params,number,previous)})
            previous=result['model'];after=trees(algorithm,previous)
            if not before<=after<=before+number:raise ValueError('Tree continuation budget mismatch')
            ledger.append({'round':rnd,'client':client,'requested':number,'before':before,'after':after,'previous_hash':prev_hash,'updated_hash':model_hash(algorithm,previous)})
        md={'params':params,'requested_trees':budget,'actual_trees':trees(algorithm,previous),'order':schedule,'seed':p['seed'],'private_hash':keys_hash(private.observation_id)}
        write_json(out/'update_ledger.json',ledger)
        return {'predictor':Predictor(mid,previous,algorithm+'_booster',pr['preprocessor'].keep,md),'metadata':md}
    if kind=='teacher':
        pr=dep[0];a=pr['aligned'];xt=pr['xt'];private=a[a.partition.eq('private')];pub=a[a.partition.eq('dpub')]
        i=p['index'];ids=sorted(private.client_id.unique());g=private if i==0 else private[private.client_id.eq(ids[i-1])]
        selection=p['seed']+10 if i==0 else p['seed']+19+i;init=p['seed'] if i==0 else p['seed']+i
        cx,cy,ctx=context(g,xt,p['cap'],selection)
        save_frame(out/'context.csv',pd.concat([ctx[['observation_id','patient_id','in_hospital_mortality']],cx],axis=1))
        md={'prediction_batch_size':c['training']['teacher_predict_batch_size'],'context_rows':len(ctx),'context_patients':ctx.patient_id.nunique(),
            'context_hash':keys_hash(ctx.observation_id),'context_selection_seed':selection,'initialization_seed':init,'configured_cap':p['cap']}
        md['requested_precision']=c['training']['teacher_precision']
        info={'index':i,'init_seed':init,'features':pr['preprocessor'].keep,'x':cx.to_numpy(),'y':cy,'metadata':md}
        # A lower requested cap can select exactly the same realized context.
        # Share that teacher's outputs too, rather than fitting identical contexts again.
        effective_training={k:v for k,v in p['training'].items() if k not in ('teacher_context_cap','teacher_local_context_cap')}
        content={'code':node['spec']['code'],'prep':node['spec']['deps'][0],'index':i,'initialization':init,
                 'context_x':hash_frame(cx),'context_y':hash_obj(cy),'backend':p['backend'],'training':effective_training,
                 'evaluation':p.get('evaluation')}
        content_key=hash_obj(content)
        def compute_teacher(dest):
            model=load_model({'teacher':info},c)
            md['actual_precision']=getattr(model.model,'precision_metadata_',{'backend':c['teacher_backend']})
            soft=prediction(model,xt.loc[pub.index],store,content_key,'dpub',c['execution']['prediction_chunk'])
            result={'teacher':info,'soft':soft,'metadata':md}
            if i==0:
                val=a[a.partition.eq('validation')];test=a[a.partition.eq('test')]
                vp=prediction(model,xt.loc[val.index],store,content_key,'validation',c['execution']['prediction_chunk'])
                tp=prediction(model,xt.loc[test.index],store,content_key,'test',c['execution']['prediction_chunk'])
                result['evaluation']=evaluate_prediction(vp,tp,pr,c,store,content_key)
            return result
        result=deepcopy(store.get(content,compute_teacher))
        md['actual_precision']=result['metadata'].get('actual_precision',{'backend':c['teacher_backend']})
        result['teacher']['metadata']=md;result['metadata']=md
        result['effective_teacher_key']=content_key
        return result
    if kind=='student':
        from xgboost import XGBRegressor
        pr=dep[0];a=pr['aligned'];xt=pr['xt'];pub=a[a.partition.eq('dpub')]
        soft=np.column_stack([v['soft'] for v in dep[1:]])
        weights=np.ones(soft.shape[1])/soft.shape[1]
        if c['training']['aggregation']=='sample_weighted' and soft.shape[1]>1:
            private=a[a.partition.eq('private')];weights=np.array([sum(private.client_id.eq(cl)) for cl in sorted(private.client_id.unique())],float);weights/=weights.sum()
        target=soft@weights;t=c['training'];params={'objective':t['distillation_objective'],'n_estimators':t['student_trees'],
            'learning_rate':t['learning_rate'],'max_depth':t['max_depth'],'tree_method':'hist','device':t['device'],
            'random_state':p['seed'],'n_jobs':t['threads'],'base_score':0.5}
        # One full student fit is the minimum restart boundary; no unverified mid-fit continuation.
        content={'code':node['spec']['code'],'kind':'student_fit','params':params,'features':pr['preprocessor'].keep,
                 'x':hash_frame(xt.loc[pub.index]),'target':hash_obj(target)}
        m=store.get(content,lambda dest:XGBRegressor(**params).fit(xt.loc[pub.index].to_numpy(),target))
        save_frame(out/'soft_targets.csv',pd.DataFrame({'observation_id':pub.observation_id.to_numpy(),'target':target}))
        md={'params':params,'teacher_task_keys':node['spec']['deps'][1:],'weights':weights,'dpub_hash':keys_hash(pub.observation_id)}
        return {'predictor':Predictor(p['model_id'],m,'distilled_xgboost',pr['preprocessor'].keep,md),'metadata':md,'effective_model_key':hash_obj(content)}
    if kind=='predict':
        model=load_model(dep[0],c);pr=dep[1];a=pr['aligned'];xt=pr['xt']
        parent=hash_obj({'code':node['spec']['code'],'model':dep[0].get('effective_model_key',node['spec']['deps'][0]),'prep':node['spec']['deps'][1]})
        vp=prediction(model,xt.loc[a[a.partition.eq('validation')].index],store,parent,'validation',c['execution']['prediction_chunk'])
        tp=prediction(model,xt.loc[a[a.partition.eq('test')].index],store,parent,'test',c['execution']['prediction_chunk'])
        ev_spec={'kind':'evaluation','parent':parent,'threshold':c['training']['validation_threshold'],'bins':c['statistics']['calibration_bins']}
        return {'evaluation':store.get(ev_spec,lambda dest:evaluate_prediction(vp,tp,pr,c,store,hash_obj(ev_spec)))}
    if kind=='shap':return shap_task(node,dep,c,store,out)
    if kind=='analysis':return analysis_task(node,dep,c,store,out)
    raise ValueError(kind)

def shap_task(node,dep,c,store,out):
    from .shap_runner import patient_sample,explain,prepare_explainer
    from .explanation_metrics import ranking
    p=node['params'];pr=dep[1];a=pr['aligned'];xt=pr['xt'];mid=p['model_id']
    background=patient_sample(a[a.partition.eq('private')],p['bg'],p['seed'])
    if p.get('selection'):
        patients=dep[2]['patients']
    else:patients=patient_sample(a[a.partition.eq('test')],p['n'],p['seed']+100)
    bx=xt.loc[background.index]
    c=deepcopy(c);c['explanation']['kernel_nsamples']=p['kernel_nsamples']
    group={'code':node['spec']['code'],'model':dep[0].get('effective_model_key',node['spec']['deps'][0]),'prep':node['spec']['deps'][1],
           'bg_hash':hash_frame(bx),'shap_seed':p['seed'],'kernel_nsamples':p['kernel_nsamples'],'rng':'patient_hash_v1','tolerance':p['tolerance']}
    pending=[];specs=[]
    shard=node['kind'] in ['shap_shard','risk_shard']
    indexes=range(min(p.get('start',0),len(patients)),min(p.get('stop',len(patients)),len(patients))) if shard else range(len(patients))
    for i in range(len(patients)):
        row=patients.iloc[i];ex=xt.loc[[patients.index[i]]]
        spec={'group':group,'patient_id':str(row.patient_id),'observation_id':str(row.observation_id),'input':hash_frame(ex)}
        specs.append(spec)
        if i in indexes and not store.valid(hash_obj(spec)):
            from .additional_tasks import reuse_patient
            if not reuse_patient(node,pr,bx,patients.iloc[i],ex,spec,c,store):pending.append(i)
    if pending:
        if not shard and len(node['deps'])>(3 if p.get('selection') else 2):
            raise ValueError('SHAP shard committed but patient checkpoint missing; aggregate cannot silently recompute')
        model=load_model(dep[0],c)
        session=model.model.prediction_session() if hasattr(model.model,'prediction_session') else nullcontext()
        with session:
            prepared=prepare_explainer(model,bx)
            for i in pending:
                ex=xt.loc[[patients.index[i]]];row_seed=int(hash_obj({'seed':p['seed'],'observation':str(patients.iloc[i].observation_id)})[:8],16)
                def compute(dest):
                    v,meta=explain(model,bx,ex,c,row_seed,prepared=prepared)
                    return {'values':v[0],'metadata':meta,'probability':float(model.predict(ex)[0])}
                store.get(specs[i],compute)
    if shard:
        keys=[hash_obj(specs[i]) for i in indexes]
        if not all(store.valid(k) for k in keys):raise ValueError('Incomplete SHAP patient shard')
        return {'row_keys':keys,'start':p['start'],'stop':p['stop'],'patient_ids':patients.iloc[list(indexes)].patient_id.astype(str).tolist()}
    if not len(patients):
        return {'values':np.empty((0,len(pr['preprocessor'].keep))),'probability':np.array([]),'patients':patients[['patient_id','observation_id','in_hospital_mortality']],'background_hash':hash_frame(bx),'features':pr['preprocessor'].keep,'expected':np.array([]),'row_keys':[],'residual':np.array([]),'params':p,'status':'undefined_no_high_risk_patients'}
    results=[store.load(hash_obj(s)) for s in specs];values=np.vstack([r['values'] for r in results]);prob=np.array([r['probability'] for r in results])
    expected=np.array([r['metadata']['expected_probability'] for r in results]);residual=prob-expected-values.sum(axis=1)
    if np.max(np.abs(residual))>c['explanation']['additivity_tolerance']:raise ValueError('SHAP aggregate residual')
    ranked=ranking(values,pr['preprocessor'].keep).merge(pd.DataFrame(dictionary(pr['dataset'])),on='feature_id',how='left',validate='one_to_one')
    save_frame(out/'ranking.csv',ranked);save_frame(out/'explained_patients.csv',patients[['patient_id','observation_id','in_hospital_mortality']])
    save_frame(out/'background.csv',background[['patient_id','observation_id']])
    np.savez_compressed(out/'shap.npz',values=values,expected=expected,probability=prob,patient_ids=patients.patient_id.to_numpy(dtype=str),observation_ids=patients.observation_id.to_numpy(dtype=str),feature_names=np.array(pr['preprocessor'].keep))
    return {'values':values,'probability':prob,'patients':patients[['patient_id','observation_id','in_hospital_mortality']],
            'background_hash':hash_frame(bx),'features':pr['preprocessor'].keep,'expected':expected,'row_keys':[hash_obj(s) for s in specs],
            'residual':residual,'params':p}

def analysis_task(node,dep,c,store,out):
    from .experiment_statistics import performance_statistics,explanation_statistics
    if c.get('_budget_correction'):
        from .budget_analysis import analyze
        return analyze(node,dep,c,store,out)
    if node['name'] in c.get('_correction',{}).get('analysis_sources',{}):
        from .correction_analysis import corrected_analysis
        return corrected_analysis(node,dep,c,store,out)
    if node['params'].get('reuse_anchor'):
        from .additional_analysis import analyze
        return analyze(node,dep,c,store,out)
    p=node['params'];by_name=dict(zip(node['deps'],dep));pr=by_name[p['prep']];test=pr['aligned'][pr['aligned'].partition.eq('test')]
    evaluations={mid:by_name[n]['evaluation'] for mid,n in p['pred'].items()}
    shaps={mid:by_name[n] for mid,n in p['shap'].items()};rows=[];exp=[];pair_results=[]
    for mid,evaluation in evaluations.items():
        rows.extend([{'model':mid,**row} for row in evaluation['points']])
        save_frame(out/f'{mid}_predictions.csv',pd.DataFrame({'patient_id':test.patient_id.to_numpy(),'observation_id':test.observation_id.to_numpy(),
            'outcome':test.in_hospital_mortality.to_numpy(),'raw':evaluation['raw'],'validation_calibrated':evaluation['validation_calibrated']}))
    for index,(left,right,comparison) in enumerate(PAIRS,1):
        predictive_result=performance_statistics(evaluations[left],evaluations[right],test,c,store,{'code':node['spec']['code']})
        sa,sb=shaps[left],shaps[right]
        if sa['patients'].observation_id.tolist()!=sb['patients'].observation_id.tolist() or sa['background_hash']!=sb['background_hash']:raise ValueError('SHAP comparison input mismatch')
        exp_result=explanation_statistics(sa,sb,c,store,{'code':node['spec']['code'],'metrics':p['explanation_metrics']})
        write_json(out/f'pair{index}_statistics.json',{'cl':left,'fl':right,'comparison':comparison,'performance':predictive_result,'explanation':{k:v for k,v in exp_result.items() if k!='local'}})
        exp.append({'cl':left,'fl':right,'comparison':comparison,**exp_result['point']})
        save_frame(out/f'pair{index}_local.csv',exp_result['local'])
        pair_results.append({'cl':left,'fl':right,'comparison':comparison})
    perf=pd.DataFrame(rows);expl=pd.DataFrame(exp)
    for table in [perf,expl]:table['dataset']=p['dataset'];table['scenario']=p['label'];table['phase']=p['phase']
    save_frame(out/'performance.csv',perf);save_frame(out/'explanation.csv',expl)
    write_json(out/'references.json',{'models':p['models'],'predictions':p['pred'],'shap':p['shap'],'dependencies':node['spec']['deps']})
    return {'performance':perf,'explanation':expl,'pairs':pair_results,'label':p['label'],'dataset':p['dataset'],'references':p}
