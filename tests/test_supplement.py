"""보완된 경로의 실질 검증. 본 연구 수치로 사용할 수 없는 fixture만 사용."""
import unittest,tempfile,json
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import numpy as np
import pandas as pd
from revision.config import defaults,validate as validate_config
from revision.fixture import make
from revision.cohort import prepare
from revision.splits import partition,skew_clients
from revision.models import train,PAIRS
from revision.context_sensitivity import run as context_run
from revision.sensitivity import run as sensitivity_run
from revision.resampling import paired_dca
from revision.io import job
from revision.shap_runner import explain,figures
from revision.explanation_metrics import compare

class SupplementTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.out=Path(self.tmp.name)
        self.c=defaults('smoke');self.c.update(source='fixture',teacher_backend='fixture_logistic')
        self.c['explanation'].update(background_sizes=[3],patient_sizes=[3],seeds=[71],primary_background=3,primary_patients=3)
    def tearDown(self):self.tmp.cleanup()
    def cohort(self,ds='mimiciv',hospitals=4):
        raw=make(ds,640)
        if ds=='eicu':
            raw['hospital_id']=raw.patient_id.map(lambda p:str(100+int(p[1:])%hospitals))
            raw['in_hospital_mortality']=raw.patient_id.map(lambda p:int((int(p[1:])//hospitals)%4==0))
            raw['death_minutes']=np.where(raw.in_hospital_mortality.eq(1),5000,np.nan)
            self.c['cohort']['hospital_count']=None
        f=prepare(raw,ds,self.c,self.out/'cohort');m=partition(f,self.c,42,self.out/'split');return f,m
    def test_context_grid_retrains_both_budget_definitions(self):
        f,m=self.cohort();context_run(f,m,self.c,42,self.out/'context')
        status=json.loads((self.out/'context'/'status.json').read_text(encoding='utf-8'))
        self.assertEqual(len(status['completed_scenarios']),4)
        budgets=pd.read_csv(self.out/'context'/'context_budgets.csv')
        total=budgets[budgets.context_mode.eq('total_budget')]
        for cap,g in total.groupby('central_cap'):
            self.assertLessEqual(g[g.role.eq('local')].context_rows.sum(),cap)
            self.assertLessEqual(g[g.role.eq('central')].context_rows.sum(),cap)
        for name in status['completed_scenarios']:
            self.assertTrue((self.out/'context'/name/'explanations'/'pair3_statistics.json').is_file())
    def test_multiple_non_iid_scenarios_execute(self):
        f,m=self.cohort();self.c['sensitivity']['non_iid_alphas']=[2.0,5.0]
        sensitivity_run(f,m,self.c,42,self.out/'conditional')
        scope=json.loads((self.out/'conditional'/'scope.json').read_text(encoding='utf-8'))
        self.assertEqual(scope['non_iid']['state'],'complete')
        for alpha in [2.0,5.0]:
            new=pd.read_csv(self.out/'conditional'/f'alpha_{alpha}'/'split_manifest.csv',keep_default_na=False)
            self.assertEqual(set(new.loc[new.partition.eq('test'),'observation_id']),set(m.loc[m.partition.eq('test'),'observation_id']))
            self.assertEqual(new.groupby('patient_id').partition.nunique().max(),1)
    def test_additional_and_random_hospital_scenarios_execute(self):
        f,m=self.cohort('eicu',8)
        self.c['sensitivity'].update(hospital_counts=[6],random_hospital_combinations=1)
        sensitivity_run(f,m,self.c,42,self.out/'conditional')
        for name,n in [('top_6',6),('random_1',4)]:
            new=pd.read_csv(self.out/'conditional'/name/'split_manifest.csv',keep_default_na=False)
            self.assertEqual(new.loc[new.partition.eq('private'),'client_id'].nunique(),n)
            self.assertTrue((self.out/'conditional'/name/'evaluation'/'performance_points.csv').is_file())
    def test_dca_ci_identity_patient_clusters_and_curve(self):
        c=self.c;c['sensitivity']['dca']=True
        ids=['a','a','b','c','c','d'];y=[0,0,0,1,1,1];p=[.2,.3,.1,.8,.9,.7]
        result=paired_dca(y,p,p,ids,c)
        self.assertEqual(len(result['draw_hashes']),4)
        for metric,r in result['metrics'].items():
            if metric.endswith('delta_cl_minus_fl'):self.assertEqual((r['estimate'],r['ci_low'],r['ci_high']),(0,0,0))
        from revision.evaluation import dca_plot
        result.update(cl='a',fl='b');dca_plot(result,self.out/'dca.png')
        self.assertTrue((self.out/'dca.png').is_file())
    def test_failed_training_cannot_be_marked_complete(self):
        f,m=self.cohort()
        with patch('revision.models._booster',side_effect=RuntimeError('injected required-model failure')):
            with self.assertRaisesRegex(RuntimeError,'injected'):train(f,m,self.c,42,self.out/'models')
        value=json.loads((self.out/'models'/'training_status.json').read_text(encoding='utf-8'))
        self.assertEqual(value['state'],'failed')
        states=json.loads((self.out/'models'/'model_states.json').read_text(encoding='utf-8'))
        self.assertEqual(states['lightgbm_cl'],'failed');self.assertFalse((self.out/'models'/'artifact_hashes.json').exists())
    def test_config_rejects_duplicate_grid_and_unsupported_dpub(self):
        c=deepcopy(self.c);c['explanation']['seeds']=[71,71]
        with self.assertRaises(AssertionError):validate_config(c)
        c=deepcopy(self.c);c['training']['seeds']=[]
        with self.assertRaises(AssertionError):validate_config(c)

    def test_unexpected_shap_class_axis_is_not_silently_selected(self):
        from revision.shap_runner import normalize_values
        with self.assertRaisesRegex(ValueError,'class count'):normalize_values([np.zeros((3,4))]*3,3,4)

    def test_numeric_text_identifiers_keep_manifest_hash_after_csv_reload(self):
        from revision.integrity_checks import csv
        from revision.io import hash_frame
        original=pd.DataFrame({'dataset':['mimiciv'],'observation_id':['mimiciv:100'],'patient_id':['001'],
            'admission_id':['002'],'stay_id':['100'],'hospital_id':['101'],'in_hospital_mortality':[1],'partition':['private'],'client_id':['101']})
        original.to_csv(self.out/'ids.csv',index=False)
        loaded=csv(self.out/'ids.csv')
        self.assertEqual(loaded.patient_id.iloc[0],'001');self.assertEqual(hash_frame(original),hash_frame(loaded))

    def test_deidentified_older_age_cannot_enter_as_actual_age(self):
        from revision.sql_builder import extraction_sql
        self.assertIn('CASE WHEN i.admission_age>=90 THEN 90',extraction_sql('mimiciii'))
        self.assertIn('p.anchor_age=91',extraction_sql('mimiciv'))
        raw=make('mimiciv',640);raw.loc[0,'admission_age']=305
        with self.assertRaisesRegex(ValueError,'Unharmonized'):prepare(raw,'mimiciv',self.c,self.out/'invalid_age')
        c=deepcopy(self.c);c['split']['dpub_source']='external'
        with self.assertRaises(AssertionError):validate_config(c)
    def test_weighted_tau_is_symmetric_and_positive_figures_not_skipped(self):
        a=np.array([[1.,2,3],[1,2,4]]);b=np.array([[3.,2,1],[4,2,1]])
        ab,_=compare(a,b,['a','b','c'],self.c);ba,_=compare(b,a,['a','b','c'],self.c)
        self.assertAlmostEqual(ab['weighted_kendall_tau'],ba['weighted_kendall_tau'])
        figures(a,pd.DataFrame(a,columns=['a','b','c']),['a','b','c'],self.out,'positive')
        self.assertTrue((self.out/'positive_beeswarm.png').is_file())
    def test_row_metadata_mismatch_fails_before_training(self):
        f,m=self.cohort();m.loc[0,'patient_id']='wrong'
        with self.assertRaisesRegex(ValueError,'alignment'):train(f,m,self.c,42,self.out/'models')

    def test_test_labels_do_not_fit_calibration_and_same_kernel_seed_repeats(self):
        from revision.evaluation import evaluate
        f,m=self.cohort();models,prep,xt,a=train(f,m,self.c,42,self.out/'models')
        evaluate(models,xt,a,self.c,self.out/'eval1');changed=a.copy()
        mask=changed.partition.eq('test');changed.loc[mask,'in_hospital_mortality']=1-changed.loc[mask,'in_hospital_mortality']
        evaluate(models,xt,changed,self.c,self.out/'eval2')
        for mid in models:
            one=json.loads((self.out/'eval1'/f'{mid}_calibration_fit.json').read_text(encoding='utf-8'))
            two=json.loads((self.out/'eval2'/f'{mid}_calibration_fit.json').read_text(encoding='utf-8'))
            self.assertEqual(one,two)
        v1,_=explain(models['xgb_feddf_fl'],xt.iloc[:3],xt.iloc[3:5],self.c,71)
        v2,_=explain(models['xgb_feddf_fl'],xt.iloc[:3],xt.iloc[3:5],self.c,71)
        np.testing.assert_allclose(v1,v2,atol=1e-10)

    def test_content_validator_rejects_duplicate_result_even_when_file_exists(self):
        from revision.evaluation import evaluate
        from revision.shap_runner import run_grid
        from revision.integrity_checks import check
        from revision.io import write_json
        self.c['datasets']=['mimiciv'];self.c['order']['enabled']=False;self.c['context_sensitivity']['enabled']=False
        f,_=self.cohort();root=self.out/'content';base=root/'mimiciv'/'all'/'s42';base.mkdir(parents=True)
        m=partition(f,self.c,42,base);models,prep,xt,a=train(f,m,self.c,42,base/'models')
        evaluate(models,xt,a,self.c,base/'evaluation');run_grid(models,xt,a,self.c,base/'explanations')
        write_json(base/'completion.json',{'state':'complete'});write_json(base/'conditional'/'scope.json',{'external_dpub':{'state':'not_adopted','reason':'fixture test'}})
        check(root,self.c,'all')
        file=base/'evaluation'/'performance_points.csv';table=pd.read_csv(file);table=pd.concat([table,table.iloc[:1]],ignore_index=True);table.to_csv(file,index=False)
        with self.assertRaisesRegex(ValueError,'consistency violations'):check(root,self.c,'all')
        result=json.loads((root/'consistency_report.json').read_text(encoding='utf-8'))
        self.assertTrue(any('duplicate performance' in x for x in result['missing_artifacts']))

if __name__=='__main__':unittest.main()
