"""Fixed-model inference with reusable patient draws and resumable statistic chunks."""
import numpy as np
from scipy.stats import rankdata
from .io import hash_obj
from .metrics import predictive
from .resampling import patient_draws,summarize
from .explanation_metrics import compare

def chunks(store,spec,count,size,make):
    rows=[]
    for start in range(0,count,size):
        stop=min(start+size,count)
        rows.extend(store.get({'statistics':spec,'start':start,'stop':stop},lambda out:make(start,stop)))
    return rows

def draws(test,c,store):
    s=c['statistics'];spec={'kind':'patient_draws_v1','ids':test.patient_id.to_numpy(dtype=str),'outcome':test.in_hospital_mortality.to_numpy(),
                            'n':s['bootstrap'],'seed':s['bootstrap_seed']}
    return store.get(spec,lambda out:list(patient_draws(test.patient_id,test.in_hospital_mortality,s['bootstrap'],s['bootstrap_seed'])))

def performance_statistics(a,b,test,c,store,lineage):
    s=c['statistics'];dd=draws(test,c,store);y=test.in_hospital_mortality.to_numpy();threshold=c['training']['validation_threshold'];result={}
    def points(yy,aa,bb):
        ma,mb=predictive(yy,aa,threshold),predictive(yy,bb,threshold)
        r={f'cl_{k}':v for k,v in ma.items()};r.update({f'fl_{k}':v for k,v in mb.items()})
        r['delta_auroc_cl_minus_fl']=ma['auroc']-mb['auroc']
        r['relative_auroc_decrease_percent']=100*r['delta_auroc_cl_minus_fl']/ma['auroc'] if ma['auroc'] else np.nan
        return r
    for kind in ['raw','validation_calibrated']:
        aa,bb=a[kind],b[kind]
        spec={'kind':'predictive_bootstrap_v1','lineage':lineage,'probability':kind,'a':hash_obj(aa),'b':hash_obj(bb),
              'patients':hash_obj(test.patient_id.to_numpy()),'y':hash_obj(y),'statistics':{k:s[k] for k in ['bootstrap','ci','bootstrap_seed']},'threshold':threshold}
        def compute(out):
            point=points(y,aa,bb)
            rows=chunks(store,spec,s['bootstrap'],c['execution']['stat_chunk'],lambda start,stop:[points(y[d],aa[d],bb[d]) for d in dd[start:stop]])
            return {'metrics':summarize(point,rows,s['bootstrap'],s['ci']),'replicates':rows,'draw_hashes':[hash_obj(d) for d in dd],
                    'method':'paired outcome-stratified patient-cluster percentile bootstrap','uncertainty_scope':'fixed model, calibration and threshold'}
        result[kind]=store.get(spec,compute)
    return result

def explanation_bootstrap(a,b,patients,features,c,store,lineage):
    s=c['statistics'];spec={'kind':'explanation_bootstrap_v2','lineage':lineage,'a':hash_obj(a),'b':hash_obj(b),'patients':hash_obj(patients.patient_id.to_numpy()),
          'y':hash_obj(patients.in_hospital_mortality.to_numpy()),'features':features,'statistics':{k:s[k] for k in ['bootstrap','ci','bootstrap_seed']},'top_k':c['explanation']['top_k'],'sign_tolerance':c['explanation']['sign_tolerance']}
    def compute(out):
        point,local=compare(a,b,features,c);point={k:v for k,v in point.items() if not k.endswith('_p')};dd=draws(patients,c,store)
        def one(d):
            r,_=compare(a[d],b[d],features,c,local_precomputed=local.iloc[d].reset_index(drop=True))
            return r
        rows=chunks(store,spec,s['bootstrap'],c['execution']['stat_chunk'],lambda start,stop:[one(d) for d in dd[start:stop]])
        return {'metrics':summarize(point,rows,s['bootstrap'],s['ci']),'replicates':rows,'draw_hashes':[hash_obj(d) for d in dd],
                'method':'paired patient-cluster resampling; global importance recalculated, fixed local rows shared','uncertainty_scope':'fixed models'}
    return store.get(spec,compute)

def permutation(a,b,c,store,lineage):
    s=c['statistics'];spec={'kind':'feature_permutation_v1','lineage':lineage,'a':hash_obj(a),'b':hash_obj(b),'statistics':{k:s[k] for k in ['permutations','permutation_seed','alternative']}}
    def compute(out):
        ra=rankdata(np.abs(a).mean(axis=0),method='average');rb=rankdata(np.abs(b).mean(axis=0),method='average')
        ra-=ra.mean();rb-=rb.mean();den=np.linalg.norm(ra)*np.linalg.norm(rb)
        if den==0:return {'status':'undefined','reason':'constant importance vector','null':[]}
        observed=float(np.dot(ra,rb)/den);rng=np.random.default_rng(s['permutation_seed'])
        # Regenerate cheap permutations to a checkpoint boundary; never repeat completed dot products.
        permutations=[rng.permutation(rb) for _ in range(s['permutations'])]
        null=chunks(store,spec,s['permutations'],c['execution']['stat_chunk'],lambda start,stop:[float(np.dot(ra,v)/den) for v in permutations[start:stop]])
        extreme=int(sum(abs(v)>=abs(observed)-1e-14 for v in null))
        return {'status':'estimated','observed_srcc':observed,'p_value':(extreme+1)/(len(null)+1),'B':len(null),'null':null,
                'alternative':'two-sided absolute correlation','limitation':'Correlated features are not fully exchangeable; exploratory p-values.'}
    return store.get(spec,compute)

def explanation_statistics(a,b,c,store,lineage):
    va,vb=a['values'],b['values'];patients=a['patients'];features=a['features'];point,local=compare(va,vb,features,c)
    local.insert(0,'observation_id',patients.observation_id.to_numpy());local.insert(1,'patient_id',patients.patient_id.to_numpy())
    local['cl_probability']=a['probability'];local['fl_probability']=b['probability'];threshold=c['training']['validation_threshold']
    ca=a['probability']>=threshold;cb=b['probability']>=threshold;high=ca|cb;both=ca&cb
    local['cl_high_risk']=ca;local['fl_high_risk']=cb;local['high_risk']=high
    highrisk={'selected_patients':int(high.sum()),'cl_high_risk_patients':int(ca.sum()),'fl_high_risk_patients':int(cb.sum()),
        'intersection_patients':int(both.sum()),'union_patients':int(high.sum()),'selection_jaccard':float(both.sum()/high.sum()) if high.any() else None,
        'definition':f'either uncalibrated probability >= {threshold}','local_metric_means':local.loc[high].select_dtypes('number').mean().to_dict() if high.any() else None}
    if high.sum()>=2:highrisk['bootstrap']=explanation_bootstrap(va[high],vb[high],patients.loc[high].reset_index(drop=True),features,c,store,{'parent':lineage,'selection':hash_obj(high)})
    return {'point':point,'local':local,'bootstrap':explanation_bootstrap(va,vb,patients,features,c,store,lineage),
            'permutation':permutation(va,vb,c,store,lineage),'high_risk':highrisk}
