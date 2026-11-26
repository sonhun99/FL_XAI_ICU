"""Requested predictive metrics, validation-only calibration, full precision."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss,brier_score_loss,confusion_matrix
from sklearn.linear_model import LogisticRegression

def predictive(y,p,threshold=0.5):
    y=np.asarray(y,int);p=np.asarray(p,float)
    if len(y)!=len(p) or not np.isin(y,[0,1]).all():raise ValueError('Prediction/label mismatch')
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('Invalid probabilities')
    tn,fp,fn,tp=confusion_matrix(y,p>=threshold,labels=[0,1]).ravel()
    def div(a,b):return float(a/b) if b else np.nan
    sensitivity=div(tp,tp+fn);specificity=div(tn,tn+fp)
    return {'auroc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else np.nan,
      'auprc_ap':float(average_precision_score(y,p)) if y.sum() else np.nan,
      'sensitivity':sensitivity,'specificity':specificity,'ppv':div(tp,tp+fp),'npv':div(tn,tn+fn),
      'f1':div(2*tp,2*tp+fp+fn),'balanced_accuracy':float((sensitivity+specificity)/2),
      'accuracy':div(tp+tn,len(y)),'brier':float(brier_score_loss(y,p)),
      'log_loss':float(log_loss(y,np.clip(p,1e-15,1-1e-15),labels=[0,1])),
      'prevalence':float(y.mean()),'threshold':float(threshold),'tp':int(tp),'tn':int(tn),'fp':int(fp),'fn':int(fn)}

def reliability(y,p,bins):
    edges=np.linspace(0,1,bins+1);index=np.minimum(np.digitize(p,edges,right=False)-1,bins-1)
    rows=[]
    for i in range(bins):
        mask=index==i;n=int(mask.sum())
        rows.append({'bin':i,'lower':edges[i],'upper':edges[i+1],'n':n,
         'mean_probability':float(np.asarray(p)[mask].mean()) if n else None,
         'event_rate':float(np.asarray(y)[mask].mean()) if n else None})
    return rows

def calibration_diagnostics(y,p):
    y=np.asarray(y,float);z=logit(np.clip(p,1e-8,1-1e-8))
    if len(np.unique(y))<2 or np.std(z)<1e-10:return {'status':'undefined','reason':'single outcome class or constant predicted logit'}
    def objective(b):
        linear=b[0]+b[1]*z
        return float(np.sum(np.logaddexp(0,linear)-y*linear))
    fit=minimize(objective,[0.0,1.0],method='BFGS')
    if not np.isfinite(fit.x).all() or abs(fit.x).max()>50:
        return {'status':'unstable','reason':'possible separation or optimization instability'}
    return {'status':'estimated' if fit.success else 'optimization_warning','intercept':float(fit.x[0]),
            'slope':float(fit.x[1]),'method':'logistic regression of outcome on predicted logit; diagnostic only, not test recalibration'}

def fit_calibrator(y,p):
    if len(np.unique(y))!=2:raise ValueError('Validation calibration requires two outcomes')
    return LogisticRegression(C=1e6,solver='lbfgs',max_iter=200).fit(logit(np.clip(p,1e-8,1-1e-8)).reshape(-1,1),y)
def calibrated(model,p):return model.predict_proba(logit(np.clip(p,1e-8,1-1e-8)).reshape(-1,1))[:,1]

def decision_curve(y,p,thresholds):
    y=np.asarray(y);p=np.asarray(p);n=len(y);rows=[]
    for t in thresholds:
        if not 0<t<1:raise ValueError('DCA threshold outside (0,1)')
        chosen=p>=t;tp=np.sum(chosen&(y==1));fp=np.sum(chosen&(y==0));weight=t/(1-t)
        rows.append({'threshold':t,'model_net_benefit':float((tp-fp*weight)/n),
                     'treat_all':float(y.mean()-(1-y.mean())*weight),'treat_none':0.0})
    return rows

