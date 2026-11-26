"""검증용 축소 설정과 본 실험 설정을 명시적으로 분리."""
from copy import deepcopy
import json
from pathlib import Path

FULL = {
    'profile': 'full', 'purpose': 'research', 'datasets': ['mimiciii','mimiciv','eicu'],
    'cohort_variants':{'mimiciii':['all'],'mimiciv':['all'],'eicu':['all']},
    'cohort': {'minimum_age':16, 'landmark_minutes':1440, 'stay_policy':'all_eligible',
               'window':'[0,1440)', 'unknown_availability':'event_time_proxy_with_limitation',
               'hospital_count':4, 'selection':'largest_eligible_hospitals', 'sample_limit':None},
    'split': {'train':0.8,'validation':0.1,'test':0.1,'dpub_fraction_of_train_patients':0.2,
              'dpub_source':'internal','group':'patient_id','stratify':'patient_max_outcome'},
    'training': {'seeds':[42,43,44,45,46], 'client_count':4,'rounds':5,'trees_per_update':50,
                 'student_trees':1000,'learning_rate':0.05,'max_depth':6,'num_leaves':31,
                 'threads':4,'device':'cpu','teacher_device':'cuda','teacher_context_cap':10000,
                 'teacher_ensembles':4,'distillation_objective':'reg:logistic',
                 'teacher_predict_batch_size':1024,'teacher_fit_mode':'fit_with_cache',
                 'teacher_expanded_kv_attention':True,
                 'teacher_fingerprint_feature':False,'teacher_precision':'autocast',
                 'teacher_memory_saving_mode':True,
                 'teacher_query_memory_saving_mode':True,
                 'aggregation':'equal','preprocessing':'pooled_private_median_no_scaling',
                 'tuning':'none_fixed_parameters','validation_threshold':0.5,'calibration':'platt'},
    'explanation': {'background_sizes':[50,100,200],'patient_sizes':[100,200,300],
                    'seeds':[71,72,73],'primary_background':100,'primary_patients':200,
                    'kernel_nsamples':200,'output':'probability','link':'identity',
                    'feature_perturbation':'interventional','additivity_tolerance':0.02,
                    'top_k':[5,10,20],'sign_tolerance':1e-6},
    'statistics': {'bootstrap':1000,'permutations':10000,'ci':0.95,
                   'bootstrap_seed':801,'permutation_seed':802,'alternative':'two-sided',
                   'srcc_categories':None,'category_reason':'Validated universal clinical cutoffs are not established; report continuous estimates and uncertainty.',
                   'p_values':'exploratory','calibration_bins':10},
    'order': {'enabled':True,'mode':'balanced_permutations','limit':None,'seed':803},
    'sensitivity': {'synthetic_dpub':False,'external_dpub':False,'non_iid_alphas':[],
                    'hospital_counts':[],'random_hospital_combinations':0,'perturbations':[],
                    'dca':False,'dca_thresholds':[0.05,0.1,0.15,0.2,0.25,0.3],
                    'nonexecution_reasons': {
                      'external_dpub':'External cohort access and schema validity require source-specific authorization and audit.',
                      'synthetic_dpub':'No clinically validated generator adopted; internal auxiliary cohort is the primary design.',
                      'non_iid':'MIMIC is a controlled IID benchmark; no heterogeneous-hospital robustness claim retained.',
                      'hospitals':'Primary scope is four largest eligible hospitals; broader representativeness is not asserted.',
                      'perturbation':'No shortcut-mitigation, causal or safety claim retained.',
                      'dca':'No clinical-utility or deployment claim retained.'}},
    'teacher_backend':'tabpfn', 'source':'database', 'fixture_patients':640,
    'teacher_context_sensitivity_caps':[10000],
    'context_sensitivity':{'enabled':True,'modes':['total_budget']},
    'analysis_design':{'mode':'reviewer_targeted','anchor_training_seed':42},
    'repository_commit':None, 'database_versions':{'mimiciii':None,'mimiciv':None,'eicu':None}
}

def defaults(profile='smoke'):
    c=deepcopy(FULL)
    if profile=='smoke':
        c.pop('analysis_design',None)
        c['profile']='smoke';c['purpose']='validation_only'
        # Validation reduces downstream repetition only; clinical SQL remains untruncated.
        c['cohort']['sample_limit']=None
        c['training'].update(seeds=[42],rounds=1,trees_per_update=3,student_trees=4,
                             teacher_context_cap=64,teacher_ensembles=1)
        c['training']['teacher_predict_batch_size']=32
        c['explanation'].update(background_sizes=[3,4],patient_sizes=[3,4],seeds=[71,72],
                                primary_background=4,primary_patients=4,kernel_nsamples=16)
        c['statistics'].update(bootstrap=4,permutations=4,calibration_bins=4)
        c['order'].update(mode='sampled_permutations',limit=2)
        c['teacher_context_sensitivity_caps']=[32,64]
        c['context_sensitivity']['modes']=['per_teacher','total_budget']
    elif profile!='full':raise ValueError('profile must be smoke or full')
    return c

def load(path=None,profile='smoke'):
    c=json.loads(Path(path).read_text(encoding='utf-8')) if path else defaults(profile)
    validate(c);return c

def validate(c):
    assert c['source'] in ('auto','database','csv','fixture')
    if c['source']=='csv': assert c.get('csv_bundle'),'CSV bundle path required'
    if c['source'] in ('auto','database','csv'):
        assert c['cohort']['sample_limit'] is None,'Clinical SQL extraction must be untruncated, including smoke validation.'
    s=c['split'];assert abs(s['train']+s['validation']+s['test']-1)<1e-10
    assert 0<s['dpub_fraction_of_train_patients']<1
    assert c['cohort']['stay_policy'] in ('first_eligible','all_eligible')
    assert c['cohort']['minimum_age']>=16
    assert c['cohort']['landmark_minutes']==1440, '24-hour design fixed; change requires new protocol.'
    assert c['training']['preprocessing']=='pooled_private_median_no_scaling'
    assert c['explanation']['output']=='probability'
    assert c['training']['aggregation'] in ('equal','sample_weighted')
    assert c['teacher_backend'] in ('tabpfn','fixture_logistic')
    assert c['training']['teacher_precision'] in ('float32','autocast')
    if c['teacher_backend']=='tabpfn' and c['training']['teacher_precision']=='autocast':
        assert str(c['training']['teacher_device']).startswith('cuda'),'Mixed precision requires NVIDIA CUDA'
    assert c['training']['teacher_fingerprint_feature'] is False
    if c['training'].get('teacher_fit_mode')=='fit_with_cache':
        assert c['training'].get('teacher_memory_saving_mode') is True
        assert c['training'].get('teacher_query_memory_saving_mode',True) in (True,False,'auto')
        maximum=1024 if c['training'].get('teacher_expanded_kv_attention',False) else 32
        assert 0<c['training']['teacher_predict_batch_size']<=maximum,'Cached query batch must respect verified GPU headroom'
    assert c['split']['dpub_source']=='internal','Only audited internal Dpub is adopted; external input requires a distinct protocol.'
    assert c['training']['rounds']>0 and c['training']['trees_per_update']>0
    assert c['training']['student_trees']>0 and c['training']['teacher_context_cap']>=2
    assert c['datasets'] and len(c['datasets'])==len(set(c['datasets']))
    assert set(c['datasets']) <= {'mimiciii','mimiciv','eicu'}
    assert set(c['datasets']) <= set(c['cohort_variants'])
    for ds,variants in c['cohort_variants'].items():
        if variants != ['all']:
            raise ValueError(f'{ds}: only the complete cohort [all] is adopted; system-specific subgroup experiments are retired')
    assert c['training']['seeds'] and len(c['training']['seeds'])==len(set(c['training']['seeds']))
    assert c['order']['mode'] in ('all_permutations','sampled_permutations','balanced_permutations','selected_permutations')
    if c.get('analysis_design'):
        assert c['analysis_design']['mode'] in ('reviewer_targeted','base_and_sides')
        assert c['analysis_design']['anchor_training_seed'] in c['training']['seeds']
    assert set(c.get('context_sensitivity',{}).get('modes',[])) <= {'per_teacher','total_budget'}
    assert all(v>=2 for v in c['teacher_context_sensitivity_caps'])
    assert c['explanation']['primary_background'] in c['explanation']['background_sizes']
    assert c['explanation']['primary_patients'] in c['explanation']['patient_sizes']
    for key in ['background_sizes','patient_sizes','seeds']:
        assert c['explanation'][key] and all(isinstance(v,int) for v in c['explanation'][key])
        assert len(c['explanation'][key])==len(set(c['explanation'][key])),'Duplicate SHAP setting keys'
    assert all(v>0 for v in c['explanation']['background_sizes']+c['explanation']['patient_sizes'])
    assert all(isinstance(v,int) and v>0 for v in c['explanation']['top_k'])
    if c['order']['mode']=='sampled_permutations':assert isinstance(c['order']['limit'],int) and c['order']['limit']>0
    for key in ['bootstrap','permutations']:assert c['statistics'][key]>0
    if c['purpose']=='research':
        assert c['profile']=='full' and c['teacher_backend']=='tabpfn'
        assert c['source'] in ('auto','database','csv') and c['cohort']['sample_limit'] is None
        assert len(c['training']['seeds'])>=3
        assert c['statistics']['bootstrap']>=1000 and c['statistics']['permutations']>=10000
        assert c['explanation']['background_sizes']==[50,100,200]
        assert c['explanation']['patient_sizes']==[100,200,300]
        assert len(c['explanation']['seeds'])>=2
        assert c['order']['enabled']

