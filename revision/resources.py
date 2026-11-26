"""설정별 작업량 및 실제 elapsed/메모리 ledger. pilot 수치를 연구 결과로 사용 금지."""
import math,time,os
from .io import write_json

def plan(c):
    if c.get('analysis_design',{}).get('mode')=='base_and_sides':
        from .experiment_plan import plan as experiment_plan
        graph=experiment_plan(c,'planning','planning')
        counts={kind:sum(n['kind']==kind for n in graph['nodes'].values()) for kind in ['cohort','prepare','tree','teacher','student','predict','shap','analysis']}
        return {'design':'base_and_sides','cohorts':len(c['datasets']),'training_seeds':[42,43,44],
                'client_orders':['1234','4321','2413'],'jobs_by_kind':counts,'base_first':True,'side_crossing':False}
    from .analysis_design import targeted,settings,model_ids,anchor,context_cases,order_cases
    if targeted(c):
        cohorts=sum(len(c['cohort_variants'][ds]) for ds in c['datasets'])
        seeds=c['training']['seeds'];calls=0;teacher_rows=0;settings_count=0
        for seed in seeds:
            cases=settings(c,seed);mids=model_ids(c,seed);settings_count+=len(cases)
            for bg,ss in dict.fromkeys((b,s) for b,n,s in cases):
                n=max(n for b,n,s in cases if b==bg and s==ss)
                calls+=len(mids)
                if 'tabpfn_cl' in mids:teacher_rows+=bg*n*c['explanation']['kernel_nsamples']
        orders=len(order_cases(list(range(c['training']['client_count'])),c))
        return {'design':'reviewer_targeted','cohorts':cohorts,'complete_training_runs':cohorts*len(seeds),
          'shap_settings_total':cohorts*settings_count,'unique_shap_model_computations':cohorts*calls,
          'tabpfn_kernel_prediction_rows_approx':cohorts*teacher_rows,
          'client_order_trainings':cohorts*sum(anchor(c,s) for s in seeds)*orders*2 if c['order']['enabled'] else 0,
          'context_control_trainings':cohorts*sum(len(context_cases(c,s)) for s in seeds),
          'bootstrap_draws_per_comparison':c['statistics']['bootstrap'],'permutations':c['statistics']['permutations'],
          'limitations':'OFAT effects conditional on anchor split; no full factorial interaction or nonanchor direct-TabPFN stability claim',
          'extrapolation_limitation':'Representative measured inference, full-budget one-patient SHAP and non-neural overhead required for ETA'}
    cohorts=sum(len(c['cohort_variants'][ds]) for ds in c['datasets']);seeds=len(c['training']['seeds'])
    e=c['explanation'];settings=len(e['background_sizes'])*len(e['patient_sizes'])*len(e['seeds'])
    orders=math.factorial(c['training']['client_count'])
    if c['order']['mode']=='sampled_permutations':orders=min(orders,c['order']['limit'])
    return {'cohorts':cohorts,'complete_training_runs':cohorts*seeds,
       'base_predictors_per_run':7,'matched_pairs_per_run':4,'shap_settings_per_run':settings,
       'primary_shap_model_calls':cohorts*seeds*settings*7,
       'client_order_trainings':cohorts*seeds*orders*2 if c['order']['enabled'] else 0,
       'context_sensitivity_trainings':cohorts*seeds*len(c['teacher_context_sensitivity_caps'])*len(c.get('context_sensitivity',{}).get('modes',[])) if c.get('context_sensitivity',{}).get('enabled') else 0,
       'bootstrap_draws_per_comparison':c['statistics']['bootstrap'],'permutation_draws_per_comparison':c['statistics']['permutations'],
       'kernel_expected_cost':'explained_patients * nsamples * background_rows prediction evaluations; TabPFN context/ensemble also affect time and GPU memory',
       'allocation_policy':'teacher prediction batches bound memory; no reduction of research SHAP/sample/replication counts on OOM',
       'extrapolation_limitation':'smoke context and approximation budgets differ; elapsed times cannot be linearly asserted as full run ETA'}

def snapshot(started):
    value={'elapsed_seconds':time.perf_counter()-started,'process_id':os.getpid()}
    try:
        import psutil
        mem=psutil.Process().memory_info();value['rss_bytes']=mem.rss
        value['peak_working_set_bytes']=getattr(mem,'peak_wset',None)
    except ImportError:
        if os.name=='nt':
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
            counters=Counters();counters.cb=ctypes.sizeof(counters)
            kernel=ctypes.WinDLL('kernel32');kernel.GetCurrentProcess.restype=wintypes.HANDLE
            psapi=ctypes.WinDLL('psapi');psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
                value['rss_bytes']=counters.WorkingSetSize;value['peak_working_set_bytes']=counters.PeakWorkingSetSize
            else:value['process_memory_status']='Windows memory API unavailable'
        else:value['process_memory_status']='psutil unavailable'
    try:
        import torch
        if torch.cuda.is_available():value['gpu_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
    except ImportError:value['gpu_memory_status']='torch unavailable'
    return value
