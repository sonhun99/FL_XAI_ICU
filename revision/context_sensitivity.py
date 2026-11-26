"""동일 split/Dpub/test에서 teacher context 예산만 변경하는 독립 실험."""
from copy import deepcopy
import time
import pandas as pd
from .models import train
from .evaluation import evaluate
from .shap_runner import evaluate_setting
from .io import save_frame,write_json,hash_frame
from .resources import snapshot
from .analysis_design import context_cases,model_ids

def run(frame,manifest,c,seed,out):
    out.mkdir(parents=True,exist_ok=False)
    settings=context_cases(c,seed)
    if not settings:
        write_json(out/'status.json',{'state':'not_scheduled','reason':'Pre-specified context control is anchor-only, or context analysis disabled; no completion claim for this run.'})
        return
    clients=manifest.loc[manifest.partition.eq('private'),'client_id'].nunique()
    results=[];budgets=[];ledger=[];e=c['explanation']
    for mode,cap in settings:
        local_cap=cap if mode=='per_teacher' else cap//clients
        if local_cap<2:raise ValueError('Total context budget cannot support two classes per teacher')
        cc=deepcopy(c);cc['training']['teacher_context_cap']=cap
        cc['training']['teacher_local_context_cap']=local_cap
        label=f'{mode}_{cap}';dest=out/label;dest.mkdir();started=time.perf_counter()
        # Retrain from the same patient partition. No result/model from another cap is reused.
        models,prep,xt,aligned=train(frame,manifest,cc,seed,dest/'models')
        perf=evaluate(models,xt,aligned,cc,dest/'evaluation')
        explanation_models={k:v for k,v in models.items() if k in model_ids(c,seed,context=True)}
        exp=evaluate_setting(explanation_models,xt,aligned,cc,e['primary_background'],e['primary_patients'],e['seeds'][0],dest/'explanations')
        for analysis,table in [('performance',perf),('explanation',pd.DataFrame(exp))]:
            table=table.copy();table['analysis']=analysis;table['context_mode']=mode;table['central_cap']=cap;table['local_cap']=local_cap
            results.append(table)
        table=pd.read_csv(dest/'models'/'teacher_context_budgets.csv');table['context_mode']=mode;table['central_cap']=cap;table['local_cap']=local_cap;budgets.append(table)
        write_json(dest/'scenario.json',{'state':'complete','context_mode':mode,'central_cap':cap,'local_cap':local_cap,
            'split_manifest_hash':hash_frame(manifest),'fixed':'cohort, private labels, Dpub, test, model parameters, training/SHAP seeds, background and explained patients',
            'remaining_difference':'one pooled teacher versus multiple local teachers; matching total requested caps does not equalize realized patient composition or architecture'})
        ledger.append({'scenario':label,**snapshot(started)})
    save_frame(out/'results.csv',pd.concat(results,ignore_index=True));save_frame(out/'context_budgets.csv',pd.concat(budgets,ignore_index=True))
    write_json(out/'status.json',{'state':'complete','expected_scenarios':[f'{m}_{cap}' for m,cap in settings],
        'completed_scenarios':[r['scenario'] for r in ledger],'resources':ledger,'purpose':c['purpose']})
