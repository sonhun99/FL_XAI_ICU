"""Patient-cluster paired draws; model-fixed CI distinct from retraining uncertainty."""
import numpy as np
from scipy.stats import rankdata
from .metrics import predictive,decision_curve
from .explanation_metrics import compare
from .io import hash_obj

def patient_draws(patient_ids,y,n,seed):
    ids=np.asarray(patient_ids).astype(str);y=np.asarray(y,int);unique=np.unique(ids)
    labels=np.array([y[ids==pid].max() for pid in unique]);rng=np.random.default_rng(seed)
    strata=[unique[labels==cl] for cl in [0,1]]
    # A SHAP explained subset can be single-class; outcome stratification then has one stratum.
    strata=[s for s in strata if len(s)]
    lookup={p:np.flatnonzero(ids==p) for p in unique}
    for _ in range(n):
        draw=np.concatenate([rng.choice(s,size=len(s),replace=True) for s in strata])
        yield np.concatenate([lookup[p] for p in draw])

def summarize(point,replicates,n_expected,level):
    values={key:[] for key in point}
    for row in replicates:
        for key in values:
            v=row.get(key,np.nan)
            if isinstance(v,(float,int,np.number)) and np.isfinite(v):values[key].append(float(v))
    result={};alpha=(1-level)/2
    for key,p in point.items():
        v=values[key]
        bounds=np.quantile(v,[alpha,1-alpha]) if v else [None,None]
        result[key]={'estimate':float(p) if np.isfinite(p) else None,'ci_low':bounds[0],'ci_high':bounds[1],
          'valid_replicates':len(v),'invalid_replicates':n_expected-len(v),
          'status':'estimated' if np.isfinite(p) and v else 'undefined',
          'reason':None if np.isfinite(p) and v else 'constant/single-class/zero-denominator or no valid replicates'}
    return result

def paired_predictive(y,a,b,patient_ids,c):
    threshold=c['training']['validation_threshold'];s=c['statistics'];ma=predictive(y,a,threshold);mb=predictive(y,b,threshold)
    point={f'cl_{k}':v for k,v in ma.items()};point.update({f'fl_{k}':v for k,v in mb.items()})
    point['delta_auroc_cl_minus_fl']=ma['auroc']-mb['auroc']
    point['relative_auroc_decrease_percent']=100*point['delta_auroc_cl_minus_fl']/ma['auroc'] if ma['auroc'] else np.nan
    rows=[];draw_hashes=[]
    y,a,b=map(np.asarray,(y,a,b))
    for draw in patient_draws(patient_ids,y,s['bootstrap'],s['bootstrap_seed']):
        draw_hashes.append(hash_obj(draw));aa=predictive(y[draw],a[draw],threshold);bb=predictive(y[draw],b[draw],threshold)
        row={f'cl_{k}':v for k,v in aa.items()};row.update({f'fl_{k}':v for k,v in bb.items()})
        row['delta_auroc_cl_minus_fl']=aa['auroc']-bb['auroc']
        row['relative_auroc_decrease_percent']=100*row['delta_auroc_cl_minus_fl']/aa['auroc'] if aa['auroc'] else np.nan
        rows.append(row)
    return {'metrics':summarize(point,rows,s['bootstrap'],s['ci']),'replicates':rows,
            'draw_hashes':draw_hashes,'method':'paired outcome-stratified patient-cluster percentile bootstrap',
            'uncertainty_scope':'fixed trained models and fixed validation calibration/threshold'}

def paired_explanation(a,b,feature_names,patient_ids,y,c):
    point,_=compare(a,b,feature_names,c);point={k:v for k,v in point.items() if not k.endswith('_p')}
    rows=[];draw_hashes=[];s=c['statistics']
    for draw in patient_draws(patient_ids,y,s['bootstrap'],s['bootstrap_seed']):
        draw_hashes.append(hash_obj(draw));row,_=compare(a[draw],b[draw],feature_names,c);rows.append(row)
    return {'metrics':summarize(point,rows,s['bootstrap'],s['ci']),'replicates':rows,'draw_hashes':draw_hashes,
            'method':'paired patient-cluster resampling of existing SHAP rows; global importance recomputed each draw',
            'uncertainty_scope':'fixed models; explanation sample uncertainty, no repeated model training'}

def permutation_null(a,b,c):
    ia=np.abs(a).mean(axis=0);ib=np.abs(b).mean(axis=0);ra=rankdata(ia,method='average');rb=rankdata(ib,method='average')
    ra=ra-ra.mean();rb=rb-rb.mean();den=np.linalg.norm(ra)*np.linalg.norm(rb)
    if den==0:return {'status':'undefined','reason':'constant importance vector','null':[]}
    observed=float(np.dot(ra,rb)/den);rng=np.random.default_rng(c['statistics']['permutation_seed'])
    n=c['statistics']['permutations'];null=np.array([np.dot(ra,rng.permutation(rb))/den for _ in range(n)])
    extreme=int(np.sum(np.abs(null)>=abs(observed)-1e-14))
    return {'status':'estimated','observed_srcc':observed,'p_value':(extreme+1)/(n+1),
            'extreme_count':extreme,'B':n,'null':null,'alternative':'two-sided absolute correlation',
            'method':'permutation of one importance vector feature correspondence; average ranks, plus-one Monte Carlo p',
            'limitation':'Correlated clinical features are not fully exchangeable; null p is not clinical validity evidence.'}

def paired_dca(y,a,b,patient_ids,c):
    """Fixed-model net benefit uncertainty and paired differences at prespecified thresholds."""
    y,a,b=map(np.asarray,(y,a,b));s=c['statistics'];thresholds=c['sensitivity']['dca_thresholds']
    def points(yy,aa,bb):
        ca=decision_curve(yy,aa,thresholds);cb=decision_curve(yy,bb,thresholds);row={}
        for ra,rb in zip(ca,cb):
            tag=format(ra['threshold'],'.17g')
            row[f'{tag}/cl']=ra['model_net_benefit'];row[f'{tag}/fl']=rb['model_net_benefit']
            row[f'{tag}/delta_cl_minus_fl']=ra['model_net_benefit']-rb['model_net_benefit']
            row[f'{tag}/treat_all']=ra['treat_all'];row[f'{tag}/treat_none']=0.0
        return row
    point=points(y,a,b);replicates=[];draw_hashes=[]
    for draw in patient_draws(patient_ids,y,s['bootstrap'],s['bootstrap_seed']):
        draw_hashes.append(hash_obj(draw));replicates.append(points(y[draw],a[draw],b[draw]))
    return {'metrics':summarize(point,replicates,s['bootstrap'],s['ci']),'draw_hashes':draw_hashes,
        'replicates':replicates,'thresholds':thresholds,'method':'paired outcome-stratified patient-cluster percentile bootstrap',
        'assumptions':'Threshold odds define false-positive relative harm; no fitted clinical intervention model. Fixed calibration and thresholds; conditional on outcome-stratified sampling.',
        'interpretation':'exploratory net benefit; not established clinical utility or deployment safety'}
