"""Rank/magnitude/sign/local agreement from the same signed SHAP matrices."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,kendalltau,weightedtau,rankdata

def _top(v,k,feature_names,inclusive=False):
    k=min(k,len(v));order=sorted(range(len(v)),key=lambda i:(-v[i],feature_names[i]))
    return set(np.flatnonzero(v>=v[order[k-1]])) if inclusive else set(order[:k])
def _overlap(a,b):return len(a&b)/len(a) if a else np.nan
def _jaccard(a,b):return len(a&b)/len(a|b) if a|b else np.nan
def _normalized(v):
    total=v.sum();return v/total if total>0 else None

def compare(a,b,feature_names,config,local_precomputed=None):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=len(feature_names):raise ValueError('Paired SHAP alignment failure')
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Invalid SHAP values')
    ia=np.abs(a).mean(axis=0);ib=np.abs(b).mean(axis=0)
    constant=np.ptp(ia)==0 or np.ptp(ib)==0
    result={'srcc':np.nan,'srcc_asymptotic_p':np.nan,'kendall_tau_b':np.nan,'weighted_kendall_tau':np.nan}
    if not constant:
        result['srcc'],result['srcc_asymptotic_p']=map(float,spearmanr(ia,ib,alternative='two-sided'))
        result['kendall_tau_b']=float(kendalltau(ia,ib,variant='b').statistic)
        result['weighted_kendall_tau']=float(weightedtau(ia,ib,rank=True,additive=True).statistic)
    na,nb=_normalized(ia),_normalized(ib)
    result['normalized_global_l1']=float(np.abs(na-nb).sum()/2) if na is not None and nb is not None else np.nan
    local=[];tol=config['explanation']['sign_tolerance'];ks=config['explanation']['top_k']
    for k in ks:
        if k>len(ia):continue
        ta,tb=_top(ia,k,feature_names),_top(ib,k,feature_names)
        result[f'top{k}_overlap']=_overlap(ta,tb);result[f'top{k}_jaccard']=_jaccard(ta,tb)
        ta,tb=_top(ia,k,feature_names,True),_top(ib,k,feature_names,True)
        result[f'top{k}_tie_inclusive_jaccard']=_jaccard(ta,tb)
    for va,vb in ([] if local_precomputed is not None else zip(a,b)):
        norm=np.linalg.norm(va)*np.linalg.norm(vb);sa=np.where(np.abs(va)<=tol,0,np.sign(va));sb=np.where(np.abs(vb)<=tol,0,np.sign(vb))
        active=(sa!=0)|(sb!=0);nactive=int(active.sum());aa,bb=_normalized(np.abs(va)),_normalized(np.abs(vb))
        row={'signed_cosine':float(np.dot(va,vb)/norm) if norm else np.nan,
             'absolute_normalized_l1':float(np.abs(aa-bb).sum()/2) if aa is not None and bb is not None else np.nan,
             'active_sign_agreement':float((sa[active]==sb[active]).mean()) if nactive else np.nan,
             'active_coverage':nactive/len(va),'all_feature_sign_agreement':float((sa==sb).mean())}
        for k in ks:
            if k<=len(va):
                ta,tb=_top(np.abs(va),k,feature_names),_top(np.abs(vb),k,feature_names)
                row[f'local_top{k}_overlap']=_overlap(ta,tb);row[f'local_top{k}_jaccard']=_jaccard(ta,tb)
        local.append(row)
    local=pd.DataFrame(local) if local_precomputed is None else local_precomputed
    for name in local:result['patient_mean_'+name]=float(local[name].mean())
    return result,local

def ranking(shap_values,feature_names):
    importance=np.abs(shap_values).mean(axis=0);total=importance.sum()
    return pd.DataFrame({'feature_id':feature_names,'mean_absolute_shap':importance,
                        'normalized_importance':importance/total if total>0 else np.repeat(np.nan,len(importance)),
                        'rank':rankdata(-importance,method='average')})

