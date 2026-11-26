"""Publication exports derived exclusively from committed DAG results."""
from pathlib import Path
from datetime import datetime
import json
import numpy as np
import pandas as pd
from .io import save_frame,write_json,hash_file
from .task_store import Store
from .dag_verify import artifact_directory

def export(root):
    root=Path(root);m=json.loads((root/'manifest.json').read_text(encoding='utf-8'));g=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    if m['state']!='completed':raise ValueError('Publication export requires completed DAG')
    store=Store(root/'checkpoints');out=root/('publication_'+datetime.now().strftime('%Y-%m-%d_%H_%M_%S_%f'));out.mkdir()
    ranks=[];top=[];bins=[];diag=[];ci=[];high=[];counts=[];budgets=[];preprocessing=[];feature_rows=[]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .features import dictionary
    for name,node in g['nodes'].items():
        kind=node['kind'];p=node['params'];ds=name.split('/')[0];scenario=name.split('/')[1]
        if kind=='prepare':
            r=store.load(node['key']);a=r['aligned']
            for part,group in a.groupby('partition'):
                counts.append({'dataset':ds,'scenario':scenario,'partition':part,'observations':len(group),'patients':group.patient_id.nunique(),'mortality':group.in_hospital_mortality.mean()})
            preprocessing.append({'dataset':ds,'scenario':scenario,**r['preprocessor'].manifest()})
        if kind=='cohort':
            a=store.load(node['key'])['frame']
            for f in dictionary(ds):
                feature=f['feature_id'];feature_rows.append({'dataset':ds,**f,'missing_fraction':float(a[feature].isna().mean())})
        if kind=='teacher':
            r=store.load(node['key']);budgets.append({'dataset':ds,'scenario':scenario,'index':p['index'],'training_seed':p['seed'],**r['metadata']})
        if kind in ['predict','teacher']:
            r=store.load(node['key'])
            if 'evaluation' not in r:continue
            mid='tabpfn_cl' if kind=='teacher' else g['nodes'][node['deps'][0]]['params']['model_id']
            ev=r['evaluation'];bins.extend({'dataset':ds,'scenario':scenario,'model':mid,**b} for b in ev['bins'])
            diag.extend({'dataset':ds,'scenario':scenario,'model':mid,'probability':k,**v} for k,v in ev['diagnostics'].items())
            if scenario=='base':
                fig,ax=plt.subplots(figsize=(6,5));ax.plot([0,1],[0,1],color='gray',linestyle='--')
                for probability in ['raw','validation_calibrated']:
                    rows=[b for b in ev['bins'] if b['probability']==probability and b['n']]
                    ax.plot([b['mean_probability'] for b in rows],[b['event_rate'] for b in rows],marker='o',label=probability)
                ax.set(xlabel='Mean predicted mortality probability',ylabel='Observed mortality fraction',title=f'{ds} / {mid}',xlim=(0,1),ylim=(0,1));ax.legend();fig.tight_layout()
                fig.savefig(out/f'{ds}_{mid}_calibration.png',dpi=300);fig.savefig(out/f'{ds}_{mid}_calibration.pdf');plt.close(fig)
        if kind=='shap':
            r=store.load(node['key']);importance=np.abs(r['values']).mean(axis=0)
            from scipy.stats import rankdata
            frame=pd.DataFrame({'feature_id':r['features'],'mean_absolute_shap':importance,'rank':rankdata(-importance,method='average'),
                                'normalized_importance':importance/importance.sum() if importance.sum() else np.nan})
            frame['dataset']=ds;frame['scenario']=scenario;frame['model']=p['model_id'];frame['background_patients']=p['bg'];frame['explained_patients']=p['n'];frame['shap_seed']=p['seed'];ranks.append(frame)
            ordered=frame.sort_values(['mean_absolute_shap','feature_id'],ascending=[False,True])
            for k in m['config']['explanation']['top_k']:
                if k>len(frame):continue
                cutoff=ordered.iloc[k-1].mean_absolute_shap;block=ordered[ordered.mean_absolute_shap>=cutoff].copy();block['k']=k;block['fixed_k_selected']=block.feature_id.isin(ordered.head(k).feature_id);top.append(block)
        if kind=='analysis':
            directory=artifact_directory(store,node['key'])
            for file in sorted(directory.glob('pair*_statistics.json')):
                z=json.loads(file.read_text(encoding='utf-8'));common={'dataset':ds,'scenario':scenario,'cl':z['cl'],'fl':z['fl'],'comparison':z['comparison']}
                for probability,result in z['performance'].items():
                    ci.extend({**common,'domain':'performance','probability':probability,'metric':k,**v} for k,v in result['metrics'].items())
                exp=z['explanation'];ci.extend({**common,'domain':'explanation','probability':'raw','metric':k,**v} for k,v in exp['bootstrap']['metrics'].items())
                high.append({**common,**{k:v for k,v in exp['high_risk'].items() if k not in ['bootstrap','local_metric_means']},'permutation_p':exp['permutation'].get('p_value')})
                if 'bootstrap' in exp['high_risk']:ci.extend({**common,'domain':'high_risk_explanation','probability':'raw','metric':k,**v} for k,v in exp['high_risk']['bootstrap']['metrics'].items())
    for filename,rows in [('calibration_bins',bins),('calibration_diagnostics',diag),('metrics_with_ci',ci),('high_risk_counts',high),('split_counts',counts),('teacher_context_budgets',budgets),('feature_dictionary_missingness',feature_rows)]:
        save_frame(out/(filename+'.csv'),pd.DataFrame(rows))
    save_frame(out/'complete_feature_rankings.csv',pd.concat(ranks,ignore_index=True));save_frame(out/'top_k_features.csv',pd.concat(top,ignore_index=True))
    write_json(out/'preprocessing.json',preprocessing)
    write_json(out/'reproducibility.json',{'config':m['config'],'runtime':m['runtime'],'environment':m['environment_signature'],'source':m.get('correction'),
         'code_hash':m['code_hash'],'input_hash':m['input_hash'],'run_id':m['run_id']})
    (out/'README.md').write_text('# 제출용 수치 산출물\n\n저장된 전체 DAG 결과에서 생성. 성능은 보정 전·후, SHAP는 보정 전 확률 기준. CI는 고정 모델에 대한 환자 재표집 불확실성. 교정 실행에서는 원 결과와 교정 결과의 출처를 reproducibility.json에 구분.\n\n그림은 기본 조건별 보정 곡선(PDF 및 300 DPI PNG). 모든 조건의 구간별 표본 수는 calibration_bins.csv에 수록. 결측률은 최종 코호트 전처리 전 값. 이 표·그림 생성은 원고·답변서의 수정 완료를 의미하지 않음.\n',encoding='utf-8')
    write_json(out/'output_hashes.json',{p.name:hash_file(p) for p in out.iterdir() if p.is_file()})
    print('PUBLICATION EXPORT',out,flush=True);return out
