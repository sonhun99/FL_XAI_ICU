"""Scheduling cannot silently skip requests or multiply independent analyses."""
import unittest,tempfile,json
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import numpy as np,pandas as pd
from revision.config import defaults
from revision.analysis_design import settings,model_ids,order_cases,context_cases
from revision.resources import plan
from revision.models import Predictor
from revision.shap_runner import run_grid,explain

class TargetedDesignTests(unittest.TestCase):
    def test_full_workload_and_anchor_roles(self):
        c=defaults('full');p=plan(c)
        self.assertEqual(len(settings(c,42)),7)
        self.assertEqual(settings(c,43),[(100,200,71)])
        self.assertNotIn('tabpfn_cl',model_ids(c,43))
        self.assertNotIn('tabpfn_cl',model_ids(c,42,True))
        self.assertEqual(context_cases(c,42),[('total_budget',10000)])
        self.assertEqual(context_cases(c,43),[])
        self.assertEqual(p['cohorts'],3)
        self.assertEqual(p['complete_training_runs'],15)
        self.assertEqual(p['tabpfn_kernel_prediction_rows_approx'],72000000)
        self.assertEqual(p['client_order_trainings'],48)
        self.assertEqual(p['context_control_trainings'],3)
    def test_balanced_orders_positions_and_uniqueness(self):
        c=defaults('full');ids=['a','b','c','d'];orders=order_cases(ids,c)
        self.assertEqual(len(orders),8);self.assertEqual(len(set(orders)),8)
        for client in ids:
            self.assertEqual([sum(row[i]==client for row in orders) for i in range(4)],[2]*4)
    def test_actual_kernel_prefix_reuse_matches_independent_calculation(self):
        from sklearn.linear_model import LogisticRegression
        rng=np.random.default_rng(90);x=pd.DataFrame(rng.normal(size=(40,6)),columns=list('abcdef'))
        labels=(x.a+x.b>0).astype(int);m=Predictor('tabpfn_cl',LogisticRegression().fit(x.to_numpy(),labels),'fixture_teacher',list(x),{'prediction_batch_size':32})
        c=defaults('smoke');c['explanation']['kernel_nsamples']=16
        large,_=explain(m,x.iloc[:4],x.iloc[10:14],c,71)
        small,_=explain(m,x.iloc[:4],x.iloc[10:13],c,71)
        np.testing.assert_allclose(large[:3],small,rtol=0,atol=1e-12)
    def test_multiple_seeds_are_scheduled_without_cartesian_grid(self):
        c=defaults('full')
        self.assertEqual(sum(len(settings(c,s)) for s in c['training']['seeds']),11)
        self.assertEqual(sum('tabpfn_cl' in model_ids(c,s) for s in c['training']['seeds']),1)

if __name__=='__main__':unittest.main()
