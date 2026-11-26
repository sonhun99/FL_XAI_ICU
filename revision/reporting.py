"""같은 manifest에서 counts/ranking/uncertainty 보충자료를 생성."""
import json
from itertools import product
import pandas as pd
from .io import save_frame,write_json

def tables(root,c):
    ranks=[];counts=[];uncertainty=[];budgets=[]
    for ds in c['datasets']:
        for variant,seed in product(c['cohort_variants'][ds],c['training']['seeds']):
            base=root/ds/variant/f's{seed}';key={'dataset':ds,'cohort_variant':variant,'training_seed':seed}
            f=base/'partition_counts.csv'
            if f.exists():
                frame=pd.read_csv(f,keep_default_na=False)
                for k,v in key.items():frame[k]=v
                counts.append(frame)
            f=base/'models'/'teacher_context_budgets.csv'
            if f.exists():
                frame=pd.read_csv(f)
                for k,v in key.items():frame[k]=v
                budgets.append(frame)
            e=c['explanation'];primary=base/'explanations'/f"bg{e['primary_background']}_n{e['primary_patients']}_s{e['seeds'][0]}"
            for f in (base/'explanations').glob('bg*/*_ranking.csv'):
                frame=pd.read_csv(f);frame['model']=f.name.removesuffix('_ranking.csv')
                for k,v in key.items():frame[k]=v
                tags=f.parent.name.split('_');frame['background_patients']=int(tags[0][2:]);frame['explained_patients']=int(tags[1][1:])
                frame['explanation_seed']=int(tags[2][1:]);ranks.append(frame)
                frame['setting']=f.parent.name;frame['is_primary_setting']=f.parent==primary
            for f in (base/'evaluation').glob('pair*_bootstrap.json'):
                value=json.loads(f.read_text(encoding='utf-8'))
                for metric,r in value['metrics'].items():uncertainty.append({**key,'analysis':'predictive','artifact':str(f.relative_to(root)),
                   'cl':value['cl'],'fl':value['fl'],'metric':metric,'ci_level':c['statistics']['ci'],**r})
            for f in (base/'explanations').glob('bg*/pair*_statistics.json'):
                value=json.loads(f.read_text(encoding='utf-8'))
                for metric,r in value['bootstrap']['metrics'].items():uncertainty.append({**key,'analysis':'explanation','setting':f.parent.name,
                   'artifact':str(f.relative_to(root)),'cl':value['cl'],'fl':value['fl'],'metric':metric,'ci_level':c['statistics']['ci'],**r})
            for scenario in (base/'context').glob('*'):
                if not scenario.is_dir():continue
                sources=list((scenario/'evaluation').glob('pair*_bootstrap.json'))+list((scenario/'explanations').glob('pair*_statistics.json'))
                for f in sources:
                    value=json.loads(f.read_text(encoding='utf-8'));metrics=value.get('metrics',value.get('bootstrap',{}).get('metrics',{}))
                    for metric,r in metrics.items():uncertainty.append({**key,'analysis':'context_sensitivity','setting':scenario.name,
                        'artifact':str(f.relative_to(root)),'cl':value['cl'],'fl':value['fl'],'metric':metric,'ci_level':c['statistics']['ci'],**r})
            for f in (base/'orders').glob('*_order_*/statistics.json'):
                value=json.loads(f.read_text(encoding='utf-8'))
                for analysis in ['predictive','explanation']:
                    for metric,r in value[analysis]['metrics'].items():uncertainty.append({**key,'analysis':'order_'+analysis,'setting':f.parent.name,
                        'artifact':str(f.relative_to(root)),'metric':metric,'ci_level':c['statistics']['ci'],**r})
    for frames,name in [(ranks,'all_feature_rankings.csv'),(counts,'all_partition_counts.csv'),(budgets,'all_teacher_context_budgets.csv')]:
        if frames:save_frame(root/name,pd.concat(frames,ignore_index=True))
    if ranks:save_frame(root/'all_primary_feature_rankings.csv',pd.concat(ranks,ignore_index=True).query('is_primary_setting'))
    if uncertainty:save_frame(root/'all_uncertainty.csv',pd.DataFrame(uncertainty))
    for name in ['all_performance_seeds.csv','all_explanation_seeds.csv','all_uncertainty.csv']:
        src=root/name
        if src.exists():
            table=pd.read_csv(src);formatted=table.copy()
            numeric=table.select_dtypes('number').columns
            for col in numeric:
                if col.endswith('_p') or col=='p_value':formatted[col]=table[col].map(lambda x:'Undefined' if pd.isna(x) else ('< 0.001' if x<.001 else f'{x:.3f}'))
                else:formatted[col]=table[col].map(lambda x:'Undefined' if pd.isna(x) else f'{x:.4f}')
            if {'ci_low','ci_high'}<=set(table):
                formatted['confidence_interval_display']=[f'[{lo:.4f}, {hi:.4f}]' if pd.notna(lo) and pd.notna(hi) else 'Undefined' for lo,hi in zip(table.ci_low,table.ci_high)]
            save_frame(root/(src.stem+'_display.csv'),formatted)
            write_json(root/(src.stem+'_display_provenance.json'),{'source':name,'rounding':'display only; original full precision preserved','rows':len(table),'columns':list(table),'p_values':'nonzero raw p retained; display threshold is p < 0.001'})
    conditional=[];contexts=[];orders=[]
    for ds in c['datasets']:
        for variant,seed in product(c['cohort_variants'][ds],c['training']['seeds']):
            base=root/ds/variant/f's{seed}';key={'dataset':ds,'cohort_variant':variant,'training_seed':seed}
            for rel,collector in [('context/results.csv',contexts),('orders/order_results.csv',orders)]:
                path=base/rel
                if path.exists():
                    frame=pd.read_csv(path)
                    for k,v in key.items():frame[k]=v
                    frame['artifact']=str(path.relative_to(root));collector.append(frame)
            path=base/'conditional'/'scope.json'
            if path.exists():
                for analysis,value in json.loads(path.read_text(encoding='utf-8')).items():conditional.append({**key,'analysis':analysis,**value})
    for collector,name in [(contexts,'all_context_sensitivity.csv'),(orders,'all_client_order_results.csv')]:
        if collector:save_frame(root/name,pd.concat(collector,ignore_index=True))
    if conditional:save_frame(root/'conditional_analysis_decisions.csv',pd.DataFrame(conditional))
    write_json(root/'metric_definitions.json',{
       'auroc':'ROC AUC; undefined for single class','auprc_ap':'sklearn average_precision_score; no-skill reference is prevalence',
       'sensitivity':'TP/(TP+FN)','specificity':'TN/(TN+FP)','ppv':'TP/(TP+FP)','npv':'TN/(TN+FN)',
       'f1':'2TP/(2TP+FP+FN)','balanced_accuracy':'(sensitivity+specificity)/2','brier':'mean squared probability error',
       'log_loss':'binary cross-entropy with clipped probabilities','undefined_predictive':'zero denominators and single-class AUC/AP are not replaced with zero',
       'srcc':'Spearman rank correlation on mean absolute SHAP; average ties; two-sided scipy asymptotic p separately from permutation p',
       'kendall_tau_b':'Kendall correlation adjusted for ties','weighted_kendall_tau':'SciPy rank=True additive=True hyperbolic weighting; no analytic p generated',
       'top_k':'fixed feature-ID tie break plus tie-inclusive secondary Jaccard','normalized_global_l1':'half L1 distance of sum-normalized mean absolute SHAP',
       'local':'signed cosine, normalized absolute attribution distance, active/all-feature sign agreement, active coverage, local top-k',
       'clinical_interpretation':'attribution agreement; not causal reasoning, safety, privacy or clinical utility'})
    write_json(root/'table_semantics.json',{'p_values':'Scientific calculations retain full precision; formatting p < 0.001 only when actual p is below threshold; never replace p by zero',
       'auroc_difference':'CL minus FL, absolute probability-scale AUC points',
       'relative_auroc_decrease_percent':'100*(CL AUC-FL AUC)/CL AUC',
       'auprc':'sklearn average_precision_score (AP), not trapezoidal PR area; prevalence is no-skill reference',
       'confidence_intervals':'two-sided percentile outcome-stratified paired patient-cluster bootstrap',
       'seed_summary':'complete re-split/re-train variability, not fixed-test paired differences across seeds',
       'feature_ranking':'full primary matched patient set ranking per seed; individual sensitivity settings stored separately',
       'research_results':c['purpose']=='research'})
