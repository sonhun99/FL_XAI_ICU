"""Reviewer-linked analysis scheduling, not a full crossed factorial experiment."""
from itertools import product,permutations
import numpy as np

ALL_MODELS=['lightgbm_cl','lightgbm_fl','xgboost_cl','xgboost_fl','tabpfn_cl','xgb_distilled_cl','xgb_feddf_fl']
MATCHED_MODELS=[m for m in ALL_MODELS if m!='tabpfn_cl']

def targeted(c):return c.get('analysis_design',{}).get('mode')=='reviewer_targeted'
def anchor(c,seed):return not targeted(c) or seed==c['analysis_design']['anchor_training_seed']
def model_ids(c,seed,context=False):
    if targeted(c) and (context or not anchor(c,seed)):return MATCHED_MODELS
    return ALL_MODELS
def settings(c,seed):
    e=c['explanation'];base=(e['primary_background'],e['primary_patients'],e['seeds'][0])
    if not targeted(c):return list(product(e['background_sizes'],e['patient_sizes'],e['seeds']))
    if not anchor(c,seed):return [base]
    cases=[base]
    cases.extend((bg,base[1],base[2]) for bg in e['background_sizes'])
    cases.extend((base[0],n,base[2]) for n in e['patient_sizes'])
    cases.extend((base[0],base[1],s) for s in e['seeds'])
    return list(dict.fromkeys(cases))
def context_cases(c,seed):
    if not c.get('context_sensitivity',{}).get('enabled') or not anchor(c,seed):return []
    return list(product(c['context_sensitivity']['modes'],c['teacher_context_sensitivity_caps']))
def order_cases(ids,c):
    ids=list(ids);mode=c['order']['mode']
    if mode=='balanced_permutations':
        # Rotations in both directions: every client occupies every position equally.
        rows=[]
        for direction in [ids,list(reversed(ids))]:
            rows.extend(tuple(direction[k:]+direction[:k]) for k in range(len(ids)))
        return list(dict.fromkeys(rows))
    rows=list(permutations(ids))
    if mode=='sampled_permutations':
        chosen=np.random.default_rng(c['order']['seed']).choice(len(rows),min(c['order']['limit'],len(rows)),replace=False)
        rows=[rows[i] for i in sorted(chosen)]
    return rows
def scope(c,seed):
    return {'design':'reviewer_targeted' if targeted(c) else 'legacy_full_grid',
      'training_seed':seed,'anchor_seed':c.get('analysis_design',{}).get('anchor_training_seed'),
      'explanation_models':model_ids(c,seed),'shap_settings':settings(c,seed),
      'client_order':bool(c['order']['enabled'] and anchor(c,seed)),
      'context_cases':context_cases(c,seed),'context_explanation_models':model_ids(c,seed,True),
      'limitations':['One-factor-at-a-time sensitivity does not establish all interactions',
                    'Direct TabPFN attribution variability across training splits is not evaluated outside anchor seed'] if targeted(c) else []}
