"""Approved extension protocol; fixed conditions recorded before new outcomes."""
from copy import deepcopy
from .models import PAIRS

def extend_plan(c,nodes,scenarios,add,analysis,shap_jobs):
    cfg=c['additional_experiments'];e=c['explanation']
    for ds in c['datasets']:
        base=nodes[f'{ds}/base/analysis']['params']
        for seed in cfg['context_seeds']:
            anchor=nodes[f'{ds}/seed_{seed}/analysis']['params'];prep=anchor['prep']
            label=f'context_seed_{seed}';local=[]
            for i in range(1,5):
                p=deepcopy(nodes[f'{ds}/seed_{seed}/teacher/{i}']['params']);p['cap']=c['training']['teacher_context_cap']//4
                local.append(add(f'{ds}/{label}/teacher/{i}','teacher',p,[prep],'side',c['teacher_backend']=='tabpfn'))
            mid='xgb_feddf_fl';models=dict(anchor['models']);pred=dict(anchor['pred']);shap=dict(anchor['shap'])
            p=deepcopy(nodes[models[mid]]['params'])
            models[mid]=add(f'{ds}/{label}/model/{mid}','student',p,[prep]+local,'side')
            pred[mid]=add(f'{ds}/{label}/predict/{mid}','predict',deepcopy(nodes[anchor['pred'][mid]]['params']),[models[mid],prep],'side')
            shap.update(shap_jobs(ds,label,{mid:models[mid]},prep,e['primary_background'],e['primary_patients'],e['seeds'][0],'side'))
            analysis(ds,label,models,pred,shap,prep,'side')
        # Only the five KernelSHAP models change. Both classifier TreeSHAP outputs remain exact source references.
        kernel={mid:n for mid,n in base['models'].items() if mid not in ['xgboost_cl','xgboost_fl']}
        for budget in cfg['kernel_budgets']:
            label=f'kernel_budget_{budget}';start=set(nodes);shap=dict(base['shap'])
            original=e['kernel_nsamples'];e['kernel_nsamples']=budget
            try:shap.update(shap_jobs(ds,label,kernel,base['prep'],e['primary_background'],e['primary_patients'],e['seeds'][0],'side'))
            finally:e['kernel_nsamples']=original
            analysis(ds,label,base['models'],base['pred'],shap,base['prep'],'side')
        # Pair-specific union, threshold unchanged. Explain one qualifying observation per patient.
        for index,(left,right,comparison) in enumerate(PAIRS,1):
            label=f'high_risk_pair{index}'
            selection=add(f'{ds}/{label}/select','risk_select',{'pair':[left,right], 'threshold':c['training']['validation_threshold'],
                'max_patients':cfg['high_risk_max_patients'],'selection_seed':cfg['high_risk_selection_seed'],
                'unit':'patient; first qualifying observation ordered by observation_id'},
                [base['prep'],base['pred'][left],base['pred'][right]],'side')
            jobs=[]
            for mid in [left,right]:
                p=deepcopy(nodes[base['shap'][mid]]['params']);p.update(n=cfg['high_risk_max_patients'],selection=selection)
                shards=[]
                if mid=='tabpfn_cl':
                    size=c.get('execution',{}).get('shap_patients_per_task',16)
                    for start in range(0,p['n'],size):
                        shards.append(add(f'{ds}/{label}/shap/{mid}/patients_{start:04d}','risk_shard',
                            {**p,'start':start,'stop':min(start+size,p['n'])},[base['models'][mid],base['prep'],selection],'side',c['teacher_backend']=='tabpfn'))
                jobs.append(add(f'{ds}/{label}/shap/{mid}','risk_shap',p,[base['models'][mid],base['prep'],selection]+shards,'side'))
            add(f'{ds}/{label}/analysis','risk_analysis',{'dataset':ds,'label':label,'pair':[left,right], 'comparison':comparison},[selection]+jobs,'side')

    from .io import hash_obj
    for name,node in list(nodes.items()):
        if node['kind']!='analysis':continue
        label=node['params']['label'];ds=node['params']['dataset']
        if label.startswith('context_seed_'):anchor=f"{ds}/seed_{label.rsplit('_',1)[1]}/analysis"
        elif label.startswith('kernel_budget_') or label in [f'order_{o}' for o in cfg['new_orders']]:anchor=f'{ds}/base/analysis'
        else:continue
        node['params']['reuse_anchor']=anchor;node['deps'].append(anchor)
        node['spec']['deps'].append(nodes[anchor]['key']);node['key']=hash_obj(node['spec'])
