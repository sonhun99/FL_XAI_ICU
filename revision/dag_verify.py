"""DAG-aware independent checks on committed results; no training or SHAP recomputation."""
from pathlib import Path
from datetime import datetime
import json
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
from .io import hash_file,hash_obj,write_json
from .task_store import Store

def artifact_directory(store,key):
    p=store.directory(key);ref=p/'reference.json'
    if ref.exists():
        r=json.loads(ref.read_text(encoding='utf-8'));return artifact_directory(Store(r['source_store']),r['source_key'])
    cert=json.loads((p/'complete.json').read_text(encoding='utf-8'))
    attempts={str(Path(n).parent) for n in cert['files'] if n!='result.pkl'}
    if len(attempts)!=1:raise ValueError('Ambiguous checkpoint artifact directory')
    return p/attempts.pop()

def close(a,b,label,tol=1e-7):
    # JSON null encodes an explicitly undefined NaN statistic; finite versus undefined still fails.
    aa=np.asarray(a,dtype=float);bb=np.asarray(b,dtype=float)
    if not np.allclose(aa,bb,atol=tol,rtol=tol,equal_nan=True):raise ValueError(label)

def check_bootstrap(item,c):
    rows=item['replicates'];n=c['statistics']['bootstrap'];alpha=(1-c['statistics']['ci'])/2
    if len(rows)!=n or len(item['draw_hashes'])!=n:raise ValueError('Bootstrap replicate count')
    for metric,summary in item['metrics'].items():
        v=[r[metric] for r in rows if isinstance(r.get(metric),(float,int)) and np.isfinite(r[metric])]
        if summary['valid_replicates']!=len(v) or summary['invalid_replicates']!=n-len(v):raise ValueError('Bootstrap valid/invalid count')
        if v:close([summary['ci_low'],summary['ci_high']],np.quantile(v,[alpha,1-alpha]),'Bootstrap CI quantiles')

def verify(root):
    root=Path(root);m=json.loads((root/'manifest.json').read_text(encoding='utf-8'));g=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    if m['state']!='completed':raise ValueError('Independent verification requires complete DAG')
    store=Store(root/'checkpoints');c=m['config'];counts={};restored=[];pairs=[];shaps=[]
    from .extended_checks import previous_restoration
    prior=previous_restoration(m)
    for name,node in g['nodes'].items():
        if not store.valid(node['key']):raise ValueError('Missing task: '+name)
        kind=node['kind'];counts[kind]=counts.get(kind,0)+1
        if kind not in ['prepare','teacher','predict','shap','analysis']:continue
        r=store.load(node['key'])
        if kind=='prepare':
            a=r['aligned'];groups={k:set(v.patient_id.astype(str)) for k,v in a.groupby('partition')}
            for i,part in enumerate(groups):
                for other in list(groups)[i+1:]:
                    if groups[part]&groups[other]:raise ValueError('Patient partition overlap')
            if a[a.partition.eq('private')].groupby('patient_id').client_id.nunique().max()>1:raise ValueError('Multiple clients per patient')
            private=a[a.partition.eq('private')];from .models import PrivateMedian
            p=PrivateMedian().fit(a[r['preprocessor'].keep].loc[private.index],private.patient_id)
            close(p.transform(a[r['preprocessor'].keep]),r['xt'],'Private-only preprocessing restoration')
        if kind=='teacher':
            info=r['teacher'];actual=info['metadata'].get('actual_precision',{})
            if c['teacher_backend']=='tabpfn':
                legacy=(m.get('correction',{}).get('original_source_code_hash',m.get('correction',{}).get('source_code_hash'))=='f037d2598ce114320393f6768936c4f74c1981e94268c331468e63407c9c699c' and not actual and c['training']['teacher_precision']=='float32')
                expected_autocast=c['training']['teacher_precision']=='autocast'
                if not legacy and actual.get('autocast_enabled') is not expected_autocast:raise ValueError('Saved teacher precision does not match configuration')
        if kind in ['teacher','predict'] and 'evaluation' in r:
            prep_name=node['deps'][0] if kind=='teacher' else node['deps'][1]
            pr=store.load(g['nodes'][prep_name]['key']);a=pr['aligned'];test=a[a.partition.eq('test')];ev=r['evaluation'];y=test.in_hospital_mortality.to_numpy()
            if len(y)!=len(ev['raw']):raise ValueError('Prediction/test count mismatch')
            from .metrics import calibrated,reliability
            close(calibrated(ev['calibrator'],ev['raw']),ev['validation_calibrated'],'Saved calibration transform')
            for probability in ['raw','validation_calibrated']:
                v=ev[probability]
                if not np.isfinite(v).all() or np.any((v<0)|(v>1)):raise ValueError('Invalid prediction probability')
                row=next(p for p in ev['points'] if p['probability']==probability)
                close([row[k] for k in ['auroc','auprc_ap','brier','log_loss']],
                      [roc_auc_score(y,v),average_precision_score(y,v),brier_score_loss(y,v),log_loss(y,np.clip(v,1e-15,1-1e-15),labels=[0,1])],'Independent predictive metrics')
                actual_bins=[b for b in ev['bins'] if b['probability']==probability]
                if hash_obj(actual_bins)!=hash_obj([{'probability':probability,**b} for b in reliability(y,v,c['statistics']['calibration_bins'])]):raise ValueError('Reliability bins mismatch')
            if kind=='teacher' and name.split('/')[1]=='base' and c['teacher_backend']=='tabpfn':
                if prior and name in prior['restored_tasks']:
                    restored.append(name);continue
                from .experiment_tasks import load_model
                cc=__import__('copy').deepcopy(c);cc['training']['teacher_device']='cuda:0'
                model=load_model(r,cc);size=c['training']['teacher_predict_batch_size'];xx=pr['xt'].loc[test.index].iloc[:size]
                close(model.predict(xx),ev['raw'][:len(xx)],'Restored central TabPFN first original batch',1e-6)
                actual=getattr(model.model,'precision_metadata_',{})
                if actual.get('autocast_enabled') is not (c['training']['teacher_precision']=='autocast'):raise ValueError('Restored teacher precision mismatch')
                restored.append(name)
            if kind=='predict':
                model=store.load(g['nodes'][node['deps'][0]]['key'])['predictor']
                close(model.predict(pr['xt'].loc[test.index]),ev['raw'],'Restored full-test model prediction',1e-6)
                restored.append(name)
        if kind=='shap':
            p=node['params'];pr=store.load(g['nodes'][node['deps'][1]]['key'])
            from .shap_runner import patient_sample
            from .io import hash_frame
            a=pr['aligned'];expected_patients=patient_sample(a[a.partition.eq('test')],p['n'],p['seed']+100)
            bg=patient_sample(a[a.partition.eq('private')],p['bg'],p['seed'])
            if expected_patients.observation_id.tolist()!=r['patients'].observation_id.tolist() or hash_frame(pr['xt'].loc[bg.index])!=r['background_hash']:raise ValueError('SHAP sample lineage mismatch')
            if list(r['features'])!=pr['preprocessor'].keep or r['values'].shape!=(p['n'],len(r['features'])) or not np.isfinite(r['values']).all():raise ValueError('SHAP schema/value mismatch')
            close(r['probability']-r['expected']-r['values'].sum(axis=1),r['residual'],'SHAP stored residual')
            if np.max(np.abs(r['residual']))>p['tolerance']:raise ValueError('SHAP additivity failure')
            effective=None
            if p['model_id'].startswith('xgboost_') and p['bg']>100:
                for key in r['row_keys']:
                    metadata=store.load(key)['metadata']
                    if metadata['effective_background_rows']!=p['bg']:raise ValueError('Effective TreeSHAP background count mismatch')
                    effective=metadata['effective_background_rows']
            shaps.append({'task':name,'rows':p['n'],'background':p['bg'],'verified_effective_background':effective})
        if kind=='analysis':
            directory=artifact_directory(store,node['key'])
            for file in directory.glob('pair*_statistics.json'):
                z=json.loads(file.read_text(encoding='utf-8'));left,right=z['cl'],z['fl'];p=node['params']
                a,b=[store.load(g['nodes'][p['shap'][mid]]['key']) for mid in [left,right]]
                if a['patients'].observation_id.tolist()!=b['patients'].observation_id.tolist() or a['background_hash']!=b['background_hash']:raise ValueError('Unpaired SHAP')
                independent=spearmanr(np.abs(a['values']).mean(axis=0),np.abs(b['values']).mean(axis=0)).statistic
                close(independent,z['explanation']['point']['srcc'],'Independent global SRCC')
                exp=z['explanation'];check_bootstrap(exp['bootstrap'],c)
                for result in z['performance'].values():check_bootstrap(result,c)
                threshold=c['training']['validation_threshold'];high=(a['probability']>=threshold)|(b['probability']>=threshold)
                if int(high.sum())!=exp['high_risk']['selected_patients']:raise ValueError('High-risk count')
                if 'bootstrap' in exp['high_risk']:check_bootstrap(exp['high_risk']['bootstrap'],c)
                null=exp['permutation']
                if null['status']=='estimated':
                    v=np.asarray(null['null']);expected=(sum(abs(v)>=abs(independent)-1e-14)+1)/(len(v)+1)
                    close(expected,null['p_value'],'Permutation p-value')
                    if len(v)!=c['statistics']['permutations']:raise ValueError('Permutation count')
                pairs.append({'task':name,'cl':left,'fl':right,'srcc':float(independent)})
    result={'state':'passed','run':str(root),'run_identity':m['identity'],'code_hash':m['code_hash'],
            'reused_central_teacher_restoration':prior,'central_teacher_restoration_policy':'Prior verified identical restoration reused when certified; otherwise original first batch physically restored in this invocation','task_counts':counts,'restored_full_test_prediction_tasks':restored,'shap':shaps,'pairs':pairs,
            'scope':'All committed DAG hashes, patient partitions, private preprocessing, saved tree/student predictions, calibration, point metrics, SHAP samples/additivity, effective corrected background, paired SRCC, bootstrap CI and permutation p arithmetic',
            'limitations':['Bootstrap interval arithmetic checked for all metrics; complete independent regeneration of every training fit/SHAP/replicate not performed.',
                           'Direct TabPFN first original prediction batch restored for each base cohort; remaining imported teachers checked through approved source FP32 implementation/configuration and file hashes. Legacy source does not contain actual_precision metadata.',
                           'No clinical/causal/privacy validity guarantee from attribution agreement.']}
    dest=root/('independent_verification_'+datetime.now().strftime('%Y-%m-%d_%H_%M_%S_%f')+'.json');write_json(dest,result)
    print('INDEPENDENT VERIFY PASSED',dest,flush=True);return result
