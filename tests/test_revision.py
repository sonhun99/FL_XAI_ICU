import unittest,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from revision.config import defaults,validate as config_validate
from revision.fixture import make
from revision.cohort import prepare
from revision.splits import partition,validate
from revision.models import PrivateMedian,context,train,train_order,PAIRS,restore
from revision.features import names
from revision.explanation_metrics import compare,ranking
from revision.resampling import patient_draws,permutation_null,paired_predictive
from revision.shap_runner import patient_sample,normalize_values,explain
from revision.sql_builder import extraction_sql
from revision.metrics import predictive,decision_curve

class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name);self.c=defaults('smoke')
        self.c.update(source='fixture',teacher_backend='fixture_logistic')
        self.raw=make('mimiciv',640)
    def tearDown(self):self.tmp.cleanup()
    def cohort(self):return prepare(self.raw,'mimiciv',self.c,self.path)
    def test_patient_partitions_and_dpub_denominator(self):
        frame=self.cohort();m=partition(frame,self.c,42,self.path)
        self.assertTrue(all(n==0 for n in validate(m).values()))
        self.assertEqual(m.groupby('patient_id').partition.nunique().max(),1)
        self.assertEqual(m[m.partition.eq('private')].client_id.nunique(),4)
        dev=m[m.partition.isin(['private','dpub'])].patient_id.nunique()
        self.assertEqual(m[m.partition.eq('dpub')].patient_id.nunique(),int(np.ceil(dev*.2)))
    def test_duplicate_source_fails_without_dedup(self):
        self.raw=pd.concat([self.raw,self.raw.iloc[:1]],ignore_index=True)
        with self.assertRaisesRegex(ValueError,'duplicate'):self.cohort()
    def test_early_death_and_post_landmark_fail(self):
        self.raw.loc[0,'death_minutes']=1200
        with self.assertRaisesRegex(ValueError,'Early death'):self.cohort()
        self.raw.loc[0,'death_minutes']=5000;self.raw.loc[0,'feature_latest_available_minutes']=1440
        with self.assertRaisesRegex(ValueError,'Post-landmark'):self.cohort()
    def test_unknown_outcome_never_alive(self):
        self.raw.loc[0,'in_hospital_mortality']=np.nan
        with self.assertRaisesRegex(ValueError,'Unknown outcome'):self.cohort()
    def test_imputer_private_only_and_all_missing(self):
        train=pd.DataFrame({'a':[1,np.nan,3],'b':[np.nan]*3});prep=PrivateMedian().fit(train,['a','b','c'])
        held=pd.DataFrame({'a':[np.nan,9999],'b':[45,99]})
        self.assertEqual(prep.transform(held).iloc[0,0],2);self.assertEqual(prep.dropped,['b'])
        self.assertEqual(prep.keep,['a']);self.assertEqual(prep.median.a,2)
    def test_labels_identifiers_not_in_features(self):
        self.assertTrue(set(names()).isdisjoint(['patient_id','in_hospital_mortality','death_minutes','hospital_id','admission_id','partition','stay_id']))
        self.assertEqual(len(names()),len(set(names())))
    def test_context_patient_groups_and_two_classes(self):
        x,y,ctx=context(self.raw,self.raw[names()].fillna(0),64,42)
        self.assertLessEqual(len(ctx),64);self.assertEqual(set(y),{0,1})
        for pid in ctx.patient_id.unique():self.assertEqual((ctx.patient_id==pid).sum(),(self.raw.patient_id==pid).sum())
    def test_sql_half_open_and_eicu_no_apache(self):
        sql=extraction_sql('eicu')
        self.assertIn('event_minutes<%(landmark)s',sql);self.assertIn('available_minutes<%(landmark)s',sql)
        self.assertNotIn('apache',sql.lower());self.assertIn("nursingchartcelltypevalname='Value'",sql)
        self.assertIn("m.unit='mmHg'",sql)
        self.assertIn('hospitaldischargestatus',sql);self.assertNotIn('ELSE 0 END in_hospital_mortality',sql)
    def test_cluster_bootstrap_never_separates_repeat_stay(self):
        ids=['a','a','b','c','d'];y=[0,0,0,1,1]
        for draw in patient_draws(ids,y,4,9):self.assertEqual(np.sum(draw==0),np.sum(draw==1))
    def test_rank_ties_constants_local_sign(self):
        a=np.array([[1.,-2,2],[2,-1,2]]);b=a.copy();p,local=compare(a,b,['a','b','c'],self.c)
        self.assertAlmostEqual(p['srcc'],1);self.assertAlmostEqual(p['patient_mean_active_sign_agreement'],1)
        self.assertAlmostEqual(p['normalized_global_l1'],0)
        zero=np.zeros((3,3));p,_=compare(zero,zero,['a','b','c'],self.c)
        self.assertTrue(np.isnan(p['srcc']));self.assertEqual(permutation_null(zero,zero,self.c)['status'],'undefined')
        r=ranking(np.array([[1,1,2]]),['a','b','c']);self.assertEqual(r['rank'].tolist(),[2.5,2.5,1])
    def test_nested_common_shap_patients_and_shapes(self):
        frame=self.cohort();a=patient_sample(frame,3,71);b=patient_sample(frame,4,71)
        self.assertEqual(a.patient_id.tolist(),b.patient_id.tolist()[:3]);self.assertEqual(a.patient_id.nunique(),3)
        values=np.ones((3,4,2));self.assertEqual(normalize_values(values,3,4).shape,(3,4))
        with self.assertRaises(ValueError):normalize_values(np.zeros((4,4)),3,4)
    def test_paired_predictive_identity(self):
        y=np.array([0,1,0,1]);p=np.array([.2,.8,.3,.7])
        r=paired_predictive(y,p,p,['a','b','c','d'],self.c)
        self.assertEqual(r['metrics']['delta_auroc_cl_minus_fl']['estimate'],0)
        self.assertEqual(r['metrics']['delta_auroc_cl_minus_fl']['ci_low'],0)
        self.assertEqual(len(r['draw_hashes']),4)
    def test_dca_reference_hand_calculation(self):
        r=decision_curve([0,1],[.2,.8],[.5])[0]
        self.assertEqual(r['model_net_benefit'],.5);self.assertEqual(r['treat_all'],0)
    def test_full_rejects_fixture_reductions(self):
        full=defaults('full');config_validate(full)
        full['teacher_backend']='fixture_logistic'
        with self.assertRaises(AssertionError):config_validate(full)

class ModelIntegrationTests(unittest.TestCase):
    setUp=SafetyTests.setUp
    tearDown=SafetyTests.tearDown
    cohort=SafetyTests.cohort
    def test_tree_continuation_soft_targets_and_serialization(self):
        f=self.cohort();m=partition(f,self.c,42,self.path)
        models,prep,xt,a=train(f,m,self.c,42,self.path/'models')
        restored,restored_prep=restore(self.path/'models',self.c,42)
        np.testing.assert_allclose(restored['tabpfn_cl'].predict(xt.iloc[:7]),models['tabpfn_cl'].predict(xt.iloc[:7]),atol=1e-7)
        self.assertEqual(len(models),7)
        self.assertEqual(models['xgboost_fl'].model.num_boosted_rounds(),12)
        self.assertEqual(models['xgboost_cl'].model.num_boosted_rounds(),12)
        soft=pd.read_csv(self.path/'models'/'soft_targets.csv')
        locals=soft[[n for n in soft if n.startswith('teacher_')]].mean(axis=1)
        np.testing.assert_allclose(locals,soft.federated_soft_target)
        self.assertEqual(models['xgb_distilled_cl'].metadata['params'],models['xgb_feddf_fl'].metadata['params'])
        bg=xt.iloc[:4];ex=xt.iloc[4:7]
        for mid in ['xgboost_cl','lightgbm_fl','xgb_feddf_fl','tabpfn_cl']:
            v,meta=explain(models[mid],bg,ex,self.c,71)
            self.assertEqual(v.shape,(3,len(prep.keep)));self.assertLessEqual(meta['maximum_additivity_residual'],.02)
        order=sorted(a.loc[a.partition.eq('private'),'client_id'].unique())
        same=train_order('xgboost',xt,a,self.c,42,order,self.path/'same_order')
        np.testing.assert_allclose(models['xgboost_fl'].predict(xt.iloc[:7]),same.predict(xt.iloc[:7]))
        modified=f.copy()
        protected=set(m.loc[~m.partition.eq('private'),'observation_id'])
        modified.loc[modified.observation_id.isin(protected),'in_hospital_mortality']=1-modified.loc[modified.observation_id.isin(protected),'in_hospital_mortality']
        changed,_,_,_=train(modified,m,self.c,42,self.path/'changed_labels')
        for name in models:np.testing.assert_allclose(models[name].predict(xt.iloc[:7]),changed[name].predict(xt.iloc[:7]),atol=1e-7)
        with (self.path/'models'/'contexts'/'central.csv').open('a',encoding='utf-8') as stream:stream.write('\n')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):restore(self.path/'models',self.c,42)

    def test_release_allowlist_and_research_guard(self):
        from revision.release import package
        from revision.io import new_run,status
        run=new_run(self.c,'release_test');status(run,'passed')
        (run/'patient_id.csv').write_text('patient_id\nprivate123\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'cannot be submitted'):package(run,self.path/'blocked_release')
        package(run,self.path/'safe_release',validation=True)
        self.assertFalse((self.path/'safe_release'/'patient_id.csv').exists())
        self.assertFalse((self.path/'safe_release'/'.env').exists())

if __name__=='__main__':unittest.main()
