"""동일 split/background/patient/seed에서 client 순서만 변경."""
from itertools import permutations
import numpy as np
import pandas as pd
from .io import save_frame,write_json
from .models import train_order
from .shap_runner import patient_sample,explain
from .explanation_metrics import compare
from .metrics import predictive
from .resampling import paired_explanation,paired_predictive,permutation_null
from .analysis_design import order_cases

def run(models,xt,aligned,c,seed,out):
    out.mkdir(parents=True,exist_ok=False)
    ids=sorted(aligned.loc[aligned.partition.eq('private'),'client_id'].unique())
    orders=order_cases(ids,c)
    e=c['explanation'];bg=patient_sample(aligned[aligned.partition.eq('private')],e['primary_background'],e['seeds'][0])
    patients=patient_sample(aligned[aligned.partition.eq('test')],e['primary_patients'],e['seeds'][0]+100)
    bx=xt.loc[bg.index];ex=xt.loc[patients.index];test=aligned[aligned.partition.eq('test')];rows=[]
    save_frame(out/'fixed_explained_patients.csv',patients[['observation_id','patient_id']]);save_frame(out/'fixed_background.csv',bg[['observation_id','patient_id']])
    for kind in ['lightgbm','xgboost']:
        reference,_=explain(models[kind+'_cl'],bx,ex,c,e['seeds'][0])
        for i,order in enumerate(orders):
            wrapper=train_order(kind,xt,aligned,c,seed,order,out/f'{kind}_order_{i+1}')
            v,m=explain(wrapper,bx,ex,c,e['seeds'][0]);point,local=compare(reference,v,list(xt.columns),c)
            p=wrapper.predict(xt.loc[test.index])
            np.savez_compressed(out/f'{kind}_order_{i+1}'/'shap.npz',values=v,feature_names=np.array(xt.columns),
                observation_ids=patients.observation_id.to_numpy(dtype=str),patient_ids=patients.patient_id.to_numpy(dtype=str),expected_value=m['expected_probability'])
            save_frame(out/f'{kind}_order_{i+1}'/'test_predictions.csv',pd.DataFrame({'observation_id':test.observation_id.to_numpy(),'probability':p}))
            write_json(out/f'{kind}_order_{i+1}'/'explanation.json',m)
            local.insert(0,'observation_id',patients.observation_id.to_numpy());local.insert(1,'patient_id',patients.patient_id.to_numpy())
            save_frame(out/f'{kind}_order_{i+1}'/'local_metrics.csv',local)
            write_json(out/f'{kind}_order_{i+1}'/'statistics.json',{
                'predictive':paired_predictive(test.in_hospital_mortality,models[kind+'_cl'].predict(xt.loc[test.index]),p,test.patient_id,c),
                'explanation':paired_explanation(reference,v,list(xt.columns),patients.patient_id,patients.in_hospital_mortality,c),
                'permutation':permutation_null(reference,v,c),'comparison':'fixed centralized model versus order-specific cyclic model',
                'order':list(order)})
            rows.append({'model':kind,'order':','.join(order),'order_index':i+1,'actual_trees':wrapper.metadata['actual_trees'],
                **predictive(test.in_hospital_mortality,p,c['training']['validation_threshold']),**point})
    save_frame(out/'order_results.csv',pd.DataFrame(rows))
    metrics=['auroc','auprc_ap','srcc','kendall_tau_b','weighted_kendall_tau']
    summaries=[]
    for kind,g in pd.DataFrame(rows).groupby('model'):
        for metric in metrics:summaries.append({'model':kind,'metric':metric,'minimum':g[metric].min(),'maximum':g[metric].max(),'mean':g[metric].mean(),'std':g[metric].std()})
    save_frame(out/'order_summary.csv',pd.DataFrame(summaries))
    write_json(out/'order_status.json',{'state':'complete','orders_per_algorithm':len(orders),'all_possible_orders':len(list(permutations(ids))),
       'fixed':'split, private/Dpub/test, preprocessing, central model, training seed, hyperparameters, requested tree budget, SHAP patients/background',
       'limitation':'actual LightGBM tree counts can differ if no valid split exists; inspect actual_trees'})
