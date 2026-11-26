"""검증 자료 재보정, 동일 test 환자의 paired 성능 평가와 보충자료."""
import pickle
import numpy as np
import pandas as pd
from .io import save_frame,write_json,keys_hash
from .metrics import predictive,reliability,calibration_diagnostics,fit_calibrator,calibrated,decision_curve
from .resampling import paired_predictive,paired_dca
from .models import PAIRS

def distributions(frame,manifest,features,out):
    a=frame.set_index('observation_id').loc[manifest.observation_id].copy();a.index=manifest.index
    a['partition']=manifest.partition.to_numpy();a['client_id']=manifest.client_id.to_numpy()
    rows=[]
    for (part,client),g in a.groupby(['partition','client_id']):
        for name in features:
            x=g[name];rows.append({'partition':part,'client_id':client,'feature_id':name,'rows':len(x),
               'missing':int(x.isna().sum()),'missing_fraction':float(x.isna().mean()),
               'mean':x.mean(),'std':x.std(),'minimum':x.min(),'q25':x.quantile(.25),'median':x.median(),
               'q75':x.quantile(.75),'maximum':x.max()})
    save_frame(out/'feature_missingness_distributions.csv',pd.DataFrame(rows))
    return rows

def evaluate(models,xt,aligned,c,out):
    out.mkdir(parents=True,exist_ok=False)
    val=aligned[aligned.partition.eq('validation')];test=aligned[aligned.partition.eq('test')]
    predictions={};rows=[];bins=[]
    for model_id,model in models.items():
        vp=model.predict(xt.loc[val.index]);tp=model.predict(xt.loc[test.index])
        cal=fit_calibrator(val.in_hospital_mortality.to_numpy(),vp);cp=calibrated(cal,tp)
        with (out/f'{model_id}_platt.pkl').open('wb') as f:pickle.dump(cal,f)
        write_json(out/f'{model_id}_calibration_fit.json',{'fit_partition':'validation','coefficient':cal.coef_,
             'intercept':cal.intercept_,'threshold':c['training']['validation_threshold'],
             'fit_patient_ids_hash':keys_hash(val.patient_id),'tuning':'fixed parameters; no test-set selection'})
        save_frame(out/f'{model_id}_validation_predictions.csv',pd.DataFrame({'observation_id':val.observation_id.to_numpy(),
           'patient_id':val.patient_id.to_numpy(),'outcome':val.in_hospital_mortality.to_numpy(),'raw_probability':vp}))
        save_frame(out/f'{model_id}_test_predictions.csv',pd.DataFrame({'observation_id':test.observation_id.to_numpy(),
           'patient_id':test.patient_id.to_numpy(),'outcome':test.in_hospital_mortality.to_numpy(),
           'raw_probability':tp,'validation_calibrated_probability':cp}))
        predictions[model_id]={'raw':tp,'validation_calibrated':cp}
        for kind,p in predictions[model_id].items():
            row={'model':model_id,'probability':kind,**predictive(test.in_hospital_mortality,p,c['training']['validation_threshold'])}
            rows.append(row)
            bins.extend([{'model':model_id,'probability':kind,**r} for r in reliability(test.in_hospital_mortality,p,c['statistics']['calibration_bins'])])
            write_json(out/f'{model_id}_{kind}_calibration_diagnostics.json',calibration_diagnostics(test.in_hospital_mortality,p))
            if c['sensitivity']['dca']:
                save_frame(out/f'{model_id}_{kind}_dca.csv',pd.DataFrame(decision_curve(test.in_hospital_mortality,p,c['sensitivity']['dca_thresholds'])))
    for pair_index,(a,b,comparison) in enumerate(PAIRS,1):
        for kind in ['raw','validation_calibrated']:
            result=paired_predictive(test.in_hospital_mortality,predictions[a][kind],predictions[b][kind],test.patient_id,c)
            result['comparison']=comparison
            result['cl']=a;result['fl']=b
            write_json(out/f'pair{pair_index}_{kind}_bootstrap.json',result)
            if c['sensitivity']['dca']:
                dca=paired_dca(test.in_hospital_mortality,predictions[a][kind],predictions[b][kind],test.patient_id,c)
                dca.update(cl=a,fl=b,comparison=comparison)
                write_json(out/f'pair{pair_index}_{kind}_dca_bootstrap.json',dca)
                dca_plot(dca,out/f'pair{pair_index}_{kind}_dca.png')
    save_frame(out/'performance_points.csv',pd.DataFrame(rows));save_frame(out/'reliability_bins.csv',pd.DataFrame(bins))
    calibration_plot(pd.DataFrame(bins),out)
    return pd.DataFrame(rows)

def dca_plot(result,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,5));thresholds=result['thresholds']
    for role,label in [('cl',result['cl']),('fl',result['fl']),('treat_all','Treat all'),('treat_none','Treat none')]:
        values=[result['metrics'][f'{format(t,".17g")}/{role}'] for t in thresholds]
        ax.plot(thresholds,[r['estimate'] for r in values],label=label)
        if role in ['cl','fl']:ax.fill_between(thresholds,[r['ci_low'] for r in values],[r['ci_high'] for r in values],alpha=.15)
    ax.set(xlabel='Prespecified mortality-risk threshold',ylabel='Net benefit',title='Exploratory decision curve with patient bootstrap CI')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)

def calibration_plot(bins,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for kind,g in bins.groupby('probability'):
        fig,ax=plt.subplots(figsize=(7,6));ax.plot([0,1],[0,1],'--',color='gray',label='Ideal')
        for name,r in g.groupby('model'):
            r=r[r.n.gt(0)];ax.plot(r.mean_probability,r.event_rate,marker='o',label=name)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean mortality probability',ylabel='Observed mortality fraction')
        ax.legend(fontsize=7);fig.tight_layout();fig.savefig(out/f'calibration_{kind}.png',dpi=160);plt.close(fig)
