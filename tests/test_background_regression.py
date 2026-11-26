import unittest
import numpy as np
import pandas as pd
from revision.experiment_plan import configuration
class BackgroundRegression(unittest.TestCase):
 def test_tree_background50_and100_match_original_library_behavior(self):
  import xgboost as xgb,shap
  from revision.models import Predictor
  from revision.shap_runner import explain
  rng=np.random.default_rng(43);x=pd.DataFrame(rng.normal(size=(230,5)),columns=list('abcde'));y=(x.a+.2*x.b>0).astype(int)
  booster=xgb.train({'objective':'binary:logistic','max_depth':2,'nthread':1,'seed':42},xgb.DMatrix(x,label=y),num_boost_round=4);model=Predictor('xgboost_cl',booster,'xgboost_booster',list(x),{})
  for count in [50,100]:
   values,md=explain(model,x.iloc[:count],x.iloc[200:205],configuration('smoke',True),71)
   ref=shap.TreeExplainer(booster,data=x.iloc[:count].to_numpy(np.float32),feature_perturbation='interventional',model_output='probability')
   self.assertEqual(md['effective_background_rows'],count);np.testing.assert_array_equal(values,ref.shap_values(x.iloc[200:205].to_numpy(np.float32),check_additivity=False))
