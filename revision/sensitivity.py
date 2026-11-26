"""조건부 분석. 사전 정의가 없는 분석은 실행 대신 명시적 사유 기록."""
from copy import deepcopy
import numpy as np
import pandas as pd
from .io import write_json,save_frame
from .splits import skew_clients,partition
from .models import train
from .evaluation import evaluate
from .shap_runner import run_grid

def experiment(frame,manifest,c,seed,out):
    out.mkdir(parents=True,exist_ok=False)
    save_frame(out/'split_manifest.csv',manifest)
    models,prep,xt,aligned=train(frame,manifest,c,seed,out/'models')
    evaluate(models,xt,aligned,c,out/'evaluation');run_grid(models,xt,aligned,c,out/'explanations')
    write_json(out/'status.json',{'state':'complete','population':'scenario-specific; no paired between-population inference'})

def run(frame,manifest,c,seed,out):
    out.mkdir(parents=True,exist_ok=False);s=c['sensitivity'];scope={}
    for name,key in [('external_dpub','external_dpub'),('synthetic_dpub','synthetic_dpub')]:
        if s[name]:
            raise ValueError(f'{name} requires approved cohort/generator provenance and a new auxiliary protocol; implicit substitution forbidden')
        scope[name]={'state':'not_adopted','reason':s['nonexecution_reasons'][key]}
    if s['non_iid_alphas']:
        if frame.dataset.iloc[0]=='eicu':raise ValueError('Cannot replace real eICU hospital clients with simulated label-skew clients')
        for i,alpha in enumerate(s['non_iid_alphas']):
            m=skew_clients(manifest,alpha,seed+100+i)
            experiment(frame,m,c,seed,out/f'alpha_{alpha}')
        scope['non_iid']={'state':'complete','alphas':s['non_iid_alphas'],'definition':'patient-group Dirichlet label skew; not real hospital shift'}
    else:scope['non_iid']={'state':'not_adopted','reason':s['nonexecution_reasons']['non_iid']}
    # Hospital scenario input must be the pre-selection eICU cohort, not the Top-4 frame.
    if s['hospital_counts'] or s['random_hospital_combinations']:
        if frame.dataset.iloc[0]!='eicu':raise ValueError('Hospital sensitivity is specific to eICU')
        hospitals=frame.groupby('hospital_id').size().sort_values(ascending=False).index.to_numpy()
        if any(n>len(hospitals) for n in s['hospital_counts']):raise ValueError('Requested hospital count exceeds eligible source hospitals')
        scenarios=[(f'top_{n}',list(hospitals[:n])) for n in s['hospital_counts']]
        rng=np.random.default_rng(seed+300)
        for i in range(s['random_hospital_combinations']):scenarios.append((f'random_{i+1}',list(rng.choice(hospitals,4,replace=False))))
        for label,ids in scenarios:
            if len(set(ids))<4:raise ValueError('Insufficient hospital clients in sensitivity input')
            f=frame[frame.hospital_id.isin(ids)].reset_index(drop=True);cc=deepcopy(c);cc['cohort']['hospital_count']=len(ids)
            tmp=out/(label+'_split');tmp.mkdir();m=partition(f,cc,seed,tmp)
            write_json(tmp/'hospital_selection.json',{'selected':ids,'seed':seed+300,'population_differs_from_primary':True})
            experiment(f,m,cc,seed,out/label)
        scope['hospitals']={'state':'complete','scenario_count':len(scenarios)}
    else:scope['hospitals']={'state':'not_adopted','reason':s['nonexecution_reasons']['hospitals']}
    if s['perturbations']:
        raise ValueError('Perturbation analysis requires a prespecified clinically defensible nuisance definition; arbitrary clinical corruption forbidden')
    scope['perturbation']={'state':'not_adopted','reason':s['nonexecution_reasons']['perturbation']}
    scope['dca']={'state':'enabled_in_evaluation' if s['dca'] else 'not_adopted','reason':None if s['dca'] else s['nonexecution_reasons']['dca']}
    write_json(out/'scope.json',scope)
