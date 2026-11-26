"""Update only affected explanation comparisons; retain original predictive statistics."""
from copy import deepcopy
from pathlib import Path
import json,shutil
import pandas as pd
from .task_store import Store
from .models import PAIRS
from .experiment_statistics import explanation_statistics
from .io import save_frame,write_json

def corrected_analysis(node,dep,c,store,out):
    p=node['params'];origin=c['_correction']['analysis_sources'][node['name']]
    source=Store(origin['store']);result=deepcopy(source.load(origin['key']))
    cert=json.loads((source.directory(origin['key'])/'complete.json').read_text(encoding='utf-8'))
    sources={Path(n).name:source.directory(origin['key'])/n for n in cert['files'] if n!='result.pkl'}
    by_name=dict(zip(node['deps'],dep));affected=[];exp=result['explanation'].copy()
    for index,(left,right,comparison) in enumerate(PAIRS,1):
        changed=any(c['_correction']['recomputed'].count(p['shap'][mid]) for mid in [left,right])
        if not changed:continue
        a,b=[by_name[p['shap'][mid]] for mid in [left,right]]
        if a['patients'].observation_id.tolist()!=b['patients'].observation_id.tolist() or a['background_hash']!=b['background_hash']:
            raise ValueError('Corrected SHAP pair inputs differ')
        stats=explanation_statistics(a,b,c,store,{'code':node['spec']['code'],'metrics':p['explanation_metrics']})
        payload=json.loads(sources[f'pair{index}_statistics.json'].read_text(encoding='utf-8'))
        payload['explanation']={k:v for k,v in stats.items() if k!='local'}
        payload['correction_provenance']={'source_run':c['_correction']['source_run'],'source_analysis_key':origin['key'],
            'changed':'explicit full TreeSHAP background; explanation statistics recomputed',
            'performance':'retained original fixed-model paired bootstrap'}
        write_json(out/f'pair{index}_statistics.json',payload);save_frame(out/f'pair{index}_local.csv',stats['local'])
        mask=exp.cl.eq(left)&exp.fl.eq(right)
        if mask.sum()!=1:raise ValueError('Missing unique corrected comparison')
        for metric,value in stats['point'].items():exp.loc[mask,metric]=value
        affected.extend([f'pair{index}_statistics.json',f'pair{index}_local.csv'])
    for name,path in sources.items():
        if name in affected or name in ['explanation.csv','references.json']:continue
        shutil.copy2(path,out/name)
    save_frame(out/'explanation.csv',exp);write_json(out/'references.json',p)
    write_json(out/'correction.json',{'source':origin,'affected_files':affected,'unchanged_performance':True})
    result['explanation']=exp;result['references']=p
    return result
