import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from revision.experiment_plan import configuration,plan
from revision.task_store import Store
from revision.correction import reference
from revision.io import hash_obj
class CorrectionTests(unittest.TestCase):
 def test_reference_tamper_and_no_compute(self):
  with tempfile.TemporaryDirectory() as d:
   src=Store(Path(d)/'source');dst=Store(Path(d)/'dest');spec={'source':1};key=hash_obj(spec);src.get(spec,lambda out:{'a':np.arange(10)})
   target={'new':1};newkey=hash_obj(target);reference(dst,newkey,src,key)
   np.testing.assert_array_equal(dst.get(target,lambda out:self.fail('recompute'))['a'],np.arange(10))
   (src.directory(key)/'result.pkl').write_bytes(b'corrupt')
   with self.assertRaises(ValueError):dst.load(newkey)
 def test_configured_conditions(self):
  c=configuration();c['training']['seeds']=[42,47];c['order']['orders']=['1234','3142'];g=plan(c,'c','i')
  self.assertEqual(g['seeds'],[42,47]);self.assertEqual(g['orders'],['1234','3142']);self.assertIn('mimiciii/seed_47/analysis',g['nodes']);self.assertIn('mimiciii/order_3142/analysis',g['nodes']);self.assertFalse(any('seed_43' in n or 'order_4321' in n for n in g['nodes']))
 def test_invalid_anchor(self):
  c=configuration();c['training']['seeds']=[43,44]
  with self.assertRaises(ValueError):plan(c,'c','i')
 def test_actual_background200(self):
  import xgboost as xgb,shap
  from revision.models import Predictor
  from revision.shap_runner import explain
  rng=np.random.default_rng(43);x=pd.DataFrame(rng.normal(size=(230,5)),columns=list('abcde'));y=(x.a+.2*x.b>0).astype(int)
  booster=xgb.train({'objective':'binary:logistic','max_depth':2,'nthread':1,'seed':42},xgb.DMatrix(x,label=y),num_boost_round=4);model=Predictor('xgboost_cl',booster,'xgboost_booster',list(x),{})
  values,md=explain(model,x.iloc[:200],x.iloc[200:205],configuration('smoke',True),71);self.assertEqual(md['effective_background_rows'],200)
  ref=shap.TreeExplainer(booster,data=shap.maskers.Independent(x.iloc[:200].to_numpy(np.float32),max_samples=200),feature_perturbation='interventional',model_output='probability')
  np.testing.assert_array_equal(values,ref.shap_values(x.iloc[200:205].to_numpy(np.float32),check_additivity=False));self.assertAlmostEqual(md['expected_probability'],float(ref.expected_value),places=12)
