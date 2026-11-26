"""Reuse fixed scientific comparisons; recompute changed performance AND explanation."""
import json,shutil
import pandas as pd
from .models import PAIRS
from .task_store import Store
from .dag_verify import artifact_directory
from .io import save_frame,write_json
from .experiment_statistics import performance_statistics,explanation_statistics

def analyze(node,dep,c,store,out):
    p=node['params'];origin=c['_budget_correction']['analyses'][node['name']];ss=Store(origin['store']);directory=artifact_directory(ss,origin['key'])
    by=dict(zip(node['deps'],dep));pr=by[p['prep']];test=pr['aligned'][pr['aligned'].partition.eq('test')]
    ev={mid:by[n]['evaluation'] for mid,n in p['pred'].items()};sh={mid:by[n] for mid,n in p['shap'].items()};rows=[];exp=[];pairs=[];reuse=[]
    for mid,v in ev.items():
        rows.extend({'model':mid,**r} for r in v['points'])
        save_frame(out/f'{mid}_predictions.csv',pd.DataFrame({'patient_id':test.patient_id.to_numpy(),'observation_id':test.observation_id.to_numpy(),
            'outcome':test.in_hospital_mortality.to_numpy(),'raw':v['raw'],'validation_calibrated':v['validation_calibrated']}))
    for index,(left,right,comparison) in enumerate(PAIRS,1):
        old=json.loads((directory/f'pair{index}_statistics.json').read_text());same_pred=all(origin['prediction_equal'][mid] for mid in [left,right]);same_shap=all(origin['shap_equal'][mid] for mid in [left,right])
        if [old['cl'],old['fl'],old['comparison']]!=[left,right,comparison]:raise ValueError('Statistical source pair mismatch')
        performance=old['performance'] if same_pred else performance_statistics(ev[left],ev[right],test,c,store,{'code':node['spec']['code']})
        if same_shap:
            explanation=old['explanation'];shutil.copy2(directory/f'pair{index}_local.csv',out/f'pair{index}_local.csv')
        else:
            a,b=sh[left],sh[right]
            if a['patients'].observation_id.tolist()!=b['patients'].observation_id.tolist() or a['background_hash']!=b['background_hash']:raise ValueError('Budget pair input mismatch')
            result=explanation_statistics(a,b,c,store,{'code':node['spec']['code'],'metrics':p['explanation_metrics']})
            explanation={k:v for k,v in result.items() if k!='local'};save_frame(out/f'pair{index}_local.csv',result['local'])
        write_json(out/f'pair{index}_statistics.json',{'cl':left,'fl':right,'comparison':comparison,'performance':performance,'explanation':explanation,
            'budget_reuse':{'source':origin['source_name'],'performance':same_pred,'explanation':same_shap}})
        exp.append({'cl':left,'fl':right,'comparison':comparison,**explanation['point']});pairs.append({'cl':left,'fl':right,'comparison':comparison})
        reuse.append({'pair':index,'performance_reused':same_pred,'explanation_reused':same_shap})
    perf=pd.DataFrame(rows);expl=pd.DataFrame(exp)
    for frame in [perf,expl]:frame['dataset']=p['dataset'];frame['scenario']=p['label'];frame['phase']=p['phase']
    save_frame(out/'performance.csv',perf);save_frame(out/'explanation.csv',expl);write_json(out/'references.json',p);write_json(out/'budget_reuse.json',reuse)
    return {'performance':perf,'explanation':expl,'pairs':pairs,'label':p['label'],'dataset':p['dataset'],'references':p}
