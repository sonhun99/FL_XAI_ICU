"""Predefined base and one-factor side DAG. No seed/order factorial crossing."""
from copy import deepcopy
from .config import defaults,validate
from .analysis_design import ALL_MODELS
from .io import hash_obj

SIDES=['seed','order','context','background','patients','shap_seed']
def configuration(profile='full',fixture=False):
    c=defaults(profile);c['training']['seeds']=[42,46,47];c['training']['teacher_precision']='float32'
    c['training']['teacher_local_context_cap']=2500 if profile=='full' else 16
    c['context_comparison_local_cap']=10000 if profile=='full' else 64
    if profile=='full':
        c['additional_experiments']={'context_seeds':[],'kernel_budgets':[],'high_risk_max_patients':300,'high_risk_selection_seed':171,'new_training_seeds':[],'new_orders':[],'reporting':'Preserve original outcomes; local2500 base protocol.'}
    c['order'].update(mode='selected_permutations',orders=['1234','4321','2413'])
    c['analysis_design']={'mode':'base_and_sides','anchor_training_seed':42}
    c['source']='auto'
    if fixture:
        if profile=='full':raise ValueError('본실험 fixture 금지')
        c['source']='fixture';c['teacher_backend']='fixture_logistic'
    c['execution']={'checkpoint_version':2,'cpu_workers':2,'stat_chunk':50,'prediction_chunk':1024,
                    'shap_patients_per_task':16}
    return c

def plan(c,code_hash,input_hash,selected=None):
    selected=SIDES if selected is None else selected; nodes={};scenarios=[]
    seeds=c["training"]["seeds"];orders=c["order"]["orders"]
    if c["training"]["client_count"]!=4 or c.get("analysis_design",{}).get("anchor_training_seed",42)!=42:raise ValueError("This design requires four clients and anchor seed42")
    if c["order"]["mode"]!="selected_permutations" or not c["order"]["enabled"]:raise ValueError("Unsupported client-order mode; do not silently ignore configuration")
    if not seeds or seeds[0]!=42 or len(set(seeds))!=len(seeds):raise ValueError("Base seed must be first and equal 42; duplicate seeds forbidden")
    if not orders or orders[0]!="1234" or len(set(orders))!=len(orders):raise ValueError("Base order must be first and equal 1234; duplicate orders forbidden")
    if any(sorted(o)!=list("1234") for o in orders):raise ValueError("Each order must permute 1234")
    def add(name,kind,params,deps=(),phase='base',gpu=False):
        spec={'code':code_hash,'input':input_hash,'kind':kind,'params':params,
              'deps':[nodes[d]['key'] for d in deps]}
        key=hash_obj(spec)
        nodes.setdefault(name,{'name':name,'key':key,'spec':spec,'kind':kind,'params':params,
                              'deps':list(deps),'phase':phase,'gpu':gpu})
        return name
    def analysis(ds,label,models,pred,shap,prep,phase):
        deps=list(dict.fromkeys([prep]+list(pred.values())+list(shap.values())))
        n=add(f'{ds}/{label}/analysis','analysis',{'dataset':ds,'label':label,'prep':prep,'models':models,'pred':pred,'shap':shap,
                   'statistics':c['statistics'],'explanation_metrics':{'top_k':c['explanation']['top_k'],'sign_tolerance':c['explanation']['sign_tolerance']},
                   'threshold':c['training']['validation_threshold'],'phase':phase},deps,phase)
        scenarios.append(n)
    def shap_jobs(ds,label,models,prep,bg,n,ss,phase):
        jobs={}
        for mid,m in models.items():
            params={'model_id':mid,'bg':bg,'n':n,'seed':ss,
                'kernel_nsamples':c['explanation']['kernel_nsamples'],'tolerance':c['explanation']['additivity_tolerance'],
                'rng':'patient_hash_v1'}
            shards=[]
            if mid=='tabpfn_cl':
                size=c.get('execution',{}).get('shap_patients_per_task',16)
                if not isinstance(size,int) or size<1:raise ValueError('shap_patients_per_task must be positive')
                for start in range(0,n,size):
                    shards.append(add(f'{ds}/{label}/shap/{mid}/patients_{start:04d}', 'shap_shard',
                        {**params,'start':start,'stop':min(start+size,n)},[m,prep],phase,c['teacher_backend']=='tabpfn'))
            jobs[mid]=add(f'{ds}/{label}/shap/{mid}','shap',params,[m,prep]+shards,phase)
        return jobs
    for ds in c['datasets']:
        cohort=add(f'{ds}/cohort','cohort',{'dataset':ds,'cohort':c['cohort'],'source':c['source'],'fixture_patients':c['fixture_patients']})
        base={}
        for seed in seeds if 'seed' in selected else seeds[:1]:
            phase='base' if seed==42 else 'side'; label='base' if seed==42 else f'seed_{seed}'
            prep=add(f'{ds}/{label}/prepare','prepare',{'seed':seed,'split':c['split'],'preprocessing':c['training']['preprocessing']},[cohort],phase)
            t=deepcopy(c['training']);t.pop('seeds');t.pop('teacher_local_context_cap',None)
            tree={k:v for k,v in t.items() if k in ['rounds','trees_per_update','learning_rate','max_depth','num_leaves','threads','device']}
            models={};pred={}
            for mid in ALL_MODELS[:4]:
                models[mid]=add(f'{ds}/{label}/model/{mid}','tree',{'model_id':mid,'seed':seed,'order':'1234','training':tree},[prep],phase)
            teachers=[]
            teacher_params={k:v for k,v in t.items() if k.startswith('teacher_') or k=='threads'}
            for index in range(5):
                cap=t['teacher_context_cap'] if index==0 else c['training'].get('teacher_local_context_cap',t['teacher_context_cap'])
                teachers.append(add(f'{ds}/{label}/teacher/{index}','teacher',{'index':index,'seed':seed,'cap':cap,
                    'backend':c['teacher_backend'],'training':teacher_params,'evaluation':{'threshold':t['validation_threshold'],'bins':c['statistics']['calibration_bins']} if index==0 else None},[prep],phase,c['teacher_backend']=='tabpfn'))
            models['tabpfn_cl']=teachers[0]
            student_params={k:v for k,v in t.items() if k in ['student_trees','distillation_objective','learning_rate','max_depth','threads','device','aggregation']}
            for mid,ts in [('xgb_distilled_cl',teachers[:1]),('xgb_feddf_fl',teachers[1:])]:
                models[mid]=add(f'{ds}/{label}/model/{mid}','student',{'model_id':mid,'seed':seed,'training':student_params},[prep]+ts,phase)
            for mid,m in models.items():
                # Central teacher already predicts validation/test while resident.
                pred[mid]=m if mid=='tabpfn_cl' else add(f'{ds}/{label}/predict/{mid}','predict',{'threshold':t['validation_threshold'],'bins':c['statistics']['calibration_bins']},[m,prep],phase)
            e=c['explanation'];shap=shap_jobs(ds,label,models,prep,e['primary_background'],e['primary_patients'],e['seeds'][0],phase)
            analysis(ds,label,models,pred,shap,prep,phase)
            if seed==42:base={'models':models,'pred':pred,'shap':shap,'prep':prep,'teachers':teachers,'tree':tree,'student':student_params,'teacher_params':teacher_params}
        if 'order' in selected:
            for order in orders[1:]:
                label=f'order_{order}';models=dict(base['models']);pred=dict(base['pred']);shap=dict(base['shap'])
                for mid in ['lightgbm_fl','xgboost_fl']:
                    models[mid]=add(f'{ds}/{label}/model/{mid}','tree',{'model_id':mid,'seed':42,'order':order,'training':base['tree']},[base['prep']],'side')
                    pred[mid]=add(f'{ds}/{label}/predict/{mid}','predict',{'threshold':c['training']['validation_threshold'],'bins':c['statistics']['calibration_bins']},[models[mid],base['prep']],'side')
                    shap.update(shap_jobs(ds,label,{mid:models[mid]},base['prep'],e['primary_background'],e['primary_patients'],e['seeds'][0],'side'))
                analysis(ds,label,models,pred,shap,base['prep'],'side')
        if 'context' in selected:
            cap=c.get('context_comparison_local_cap',c['training']['teacher_context_cap']//4)
            label=f'context_local_{cap}' if 'context_comparison_local_cap' in c else 'context_total_budget';local=[]
            for i in range(1,5):
                local.append(add(f'{ds}/{label}/teacher/{i}','teacher',{'index':i,'seed':42,'cap':cap,'backend':c['teacher_backend'],'training':base['teacher_params']},[base['prep']],'side',c['teacher_backend']=='tabpfn'))
            models=dict(base['models']);pred=dict(base['pred']);shap=dict(base['shap']);mid='xgb_feddf_fl'
            models[mid]=add(f'{ds}/{label}/model/{mid}','student',{'model_id':mid,'seed':42,'training':base['student']},[base['prep']]+local,'side')
            pred[mid]=add(f'{ds}/{label}/predict/{mid}','predict',{'threshold':c['training']['validation_threshold'],'bins':c['statistics']['calibration_bins']},[models[mid],base['prep']],'side')
            shap.update(shap_jobs(ds,label,{mid:models[mid]},base['prep'],e['primary_background'],e['primary_patients'],e['seeds'][0],'side'))
            analysis(ds,label,models,pred,shap,base['prep'],'side')
        settings=[]
        if 'background' in selected:settings += [(f'background_{b}',b,e['primary_patients'],e['seeds'][0]) for b in e['background_sizes'] if b!=e['primary_background']]
        if 'patients' in selected:settings += [(f'patients_{n}',e['primary_background'],n,e['seeds'][0]) for n in e['patient_sizes'] if n!=e['primary_patients']]
        if 'shap_seed' in selected:settings += [(f'shap_seed_{s}',e['primary_background'],e['primary_patients'],s) for s in e['seeds'][1:]]
        for label,b,n,s in settings:
            shap=shap_jobs(ds,label,base['models'],base['prep'],b,n,s,'side')
            analysis(ds,label,base['models'],base['pred'],shap,base['prep'],'side')
    if c.get('additional_experiments'):
        from .additional_plan import extend_plan
        extend_plan(c,nodes,scenarios,add,analysis,shap_jobs)
    return {'nodes':nodes,'scenarios':scenarios,'base_gate':[n for n in scenarios if nodes[n]['phase']=='base'],
            'seeds':seeds,'orders':orders,'limitations':['Selected orders are not necessarily position-balanced or exhaustive.',
            'Seed comparisons are descriptive across different patient partitions.']}
