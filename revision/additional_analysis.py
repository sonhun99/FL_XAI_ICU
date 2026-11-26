"""Reuse unaffected paired inference in one-factor side analyses."""
import json,shutil
import pandas as pd
from .models import PAIRS
from .dag_verify import artifact_directory
from .io import write_json,save_frame
from .experiment_statistics import performance_statistics,explanation_statistics

def analyze(node,dep,c,store,out):
    p=node['params'];by=dict(zip(node['deps'],dep));pr=by[p['prep']];test=pr['aligned'][pr['aligned'].partition.eq('test')]
    # The existing anchor analysis is an explicit dependency, so parallel execution cannot race it.
    anchor=dep[-1];ap=anchor['references'];anchor_key=node['spec']['deps'][-1];directory=artifact_directory(store,anchor_key)
    ev={mid:by[n]['evaluation'] for mid,n in p['pred'].items()};sh={mid:by[n] for mid,n in p['shap'].items()};rows=[];exp=[];pairs=[];reuse=[]
    for mid,v in ev.items():
        rows.extend({'model':mid,**row} for row in v['points'])
        save_frame(out/f'{mid}_predictions.csv',pd.DataFrame({'patient_id':test.patient_id.to_numpy(),'observation_id':test.observation_id.to_numpy(),
            'outcome':test.in_hospital_mortality.to_numpy(),'raw':v['raw'],'validation_calibrated':v['validation_calibrated']}))
    for index,(left,right,comparison) in enumerate(PAIRS,1):
        unchanged_pred=all(p['pred'][k]==ap['pred'][k] for k in [left,right]);unchanged_shap=all(p['shap'][k]==ap['shap'][k] for k in [left,right])
        origin=json.loads((directory/f'pair{index}_statistics.json').read_text(encoding='utf-8'))
        predictive=origin['performance'] if unchanged_pred else performance_statistics(ev[left],ev[right],test,c,store,{'code':node['spec']['code']})
        if unchanged_shap:
            explanation=origin['explanation'];shutil.copy2(directory/f'pair{index}_local.csv',out/f'pair{index}_local.csv')
        else:
            a,b=sh[left],sh[right]
            if a['patients'].observation_id.tolist()!=b['patients'].observation_id.tolist() or a['background_hash']!=b['background_hash']:raise ValueError('Additional SHAP pair input mismatch')
            stats=explanation_statistics(a,b,c,store,{'code':node['spec']['code'],'metrics':p['explanation_metrics']})
            explanation={k:v for k,v in stats.items() if k!='local'};save_frame(out/f'pair{index}_local.csv',stats['local'])
        write_json(out/f'pair{index}_statistics.json',{'cl':left,'fl':right,'comparison':comparison,'performance':predictive,'explanation':explanation,
            'reuse':{'anchor':ap['label'],'performance':unchanged_pred,'explanation':unchanged_shap}})
        exp.append({'cl':left,'fl':right,'comparison':comparison,**explanation['point']});pairs.append({'cl':left,'fl':right,'comparison':comparison})
        reuse.append({'pair':index,'performance_reused':unchanged_pred,'explanation_reused':unchanged_shap})
    perf=pd.DataFrame(rows);expl=pd.DataFrame(exp)
    for table in [perf,expl]:table['dataset']=p['dataset'];table['scenario']=p['label'];table['phase']=p['phase']
    save_frame(out/'performance.csv',perf);save_frame(out/'explanation.csv',expl);write_json(out/'references.json',p);write_json(out/'reuse.json',reuse)
    return {'performance':perf,'explanation':expl,'pairs':pairs,'label':p['label'],'dataset':p['dataset'],'references':p}
