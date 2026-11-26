import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from revision.extended_publication import diagnostic_details
from revision.experiment_plan import configuration,plan
class ExtendedTests(unittest.TestCase):
 def test_recovery_registered_before_source_audit(self):
  from revision.correction import correct
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)
   with patch('revision.correction.ROOT',root),patch('revision.correction.source_audit',side_effect=ValueError('interrupted validation')):
    with self.assertRaisesRegex(ValueError,'interrupted'):correct(root/'old')
   self.assertEqual(json.loads((root/'active_correction.json').read_text())['source_run'],str((root/'old').resolve()))
 def test_unsupported_client_anchor_or_order_mode_rejected(self):
  for category,key,value in [('training','client_count',3),('analysis_design','anchor_training_seed',43),('order','enabled',False),('order','mode','balanced')]:
   c=configuration();c[category][key]=value
   with self.assertRaises(ValueError):plan(c,'code','input')
 def test_calibration_warning_and_original_parameters_retained(self):
  p=np.linspace(.02,.8,100);y=np.random.default_rng(1).binomial(1,p);original={'status':'optimization_warning','intercept':.01,'slope':1.01,'method':'diagnostic'}
  details=diagnostic_details(y,p,original)
  self.assertEqual(details['status'],'optimization_warning');self.assertEqual(details['intercept'],.01);self.assertEqual(details['slope'],1.01)
  self.assertTrue(np.isfinite(details['original_gradient_infinity_norm']));self.assertIn('independent_message',details)
