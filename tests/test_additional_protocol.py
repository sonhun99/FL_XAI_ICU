import unittest
from copy import deepcopy
from revision.experiment_plan import configuration,plan
from revision.additional_run import PROTOCOL

class AdditionalProtocolTests(unittest.TestCase):
 def configs(self):
  old=configuration('full');old['source']='csv';old['csv_bundle']='not_read_for_graph'
  new=deepcopy(old);new['training']['seeds']=[42,43,44,46,47];new['order']['orders']+=PROTOCOL['new_orders'];new['additional_experiments']=deepcopy(PROTOCOL)
  return old,new
 def test_undefined_statistic_json_null(self):
  import numpy as np
  from revision.dag_verify import close
  close(np.nan,None,'both undefined')
  with self.assertRaises(ValueError):close(1.0,None,'finite differs from undefined')
 def test_legacy_execution_without_shard_size(self):
  _,c=self.configs();c['execution'].pop('shap_patients_per_task',None);g=plan(c,'code','input')
  risk=[n for n in g['nodes'].values() if n['kind']=='risk_shard'];self.assertTrue(risk)
  self.assertTrue(all(n['params']['stop']-n['params']['start']<=16 for n in risk))
 def test_existing_jobs_unchanged(self):
  old,new=self.configs();a=plan(old,'same_code','same_input');b=plan(new,'same_code','same_input')
  for name,node in a['nodes'].items():self.assertEqual(node,b['nodes'][name],name)
  self.assertEqual(len(a['scenarios']),36);self.assertEqual(len(b['scenarios']),57)
 def test_new_seeds_include_all_seven_models_and_shap(self):
  _,c=self.configs();g=plan(c,'code','input')
  for ds in c['datasets']:
   for seed in [46,47]:
    p=g['nodes'][f'{ds}/seed_{seed}/analysis']['params'];self.assertEqual(len(p['shap']),7);self.assertIn('tabpfn_cl',p['shap'])
 def test_order_does_not_recompute_unaffected_models(self):
  _,c=self.configs();g=plan(c,'code','input')
  for ds in c['datasets']:
   base=g['nodes'][f'{ds}/base/analysis']['params']
   for order in PROTOCOL['new_orders']:
    p=g['nodes'][f'{ds}/order_{order}/analysis']['params']
    for mid in base['models']:
     if mid not in ['lightgbm_fl','xgboost_fl']:
      self.assertEqual(p['models'][mid],base['models'][mid]);self.assertEqual(p['shap'][mid],base['shap'][mid])
 def test_context_seed_pairing_and_no_seed_order_cross(self):
  _,c=self.configs();g=plan(c,'code','input')
  for ds in c['datasets']:
   for seed in [43,44]:
    p=g['nodes'][f'{ds}/context_seed_{seed}/analysis']['params'];a=g['nodes'][f'{ds}/seed_{seed}/analysis']['params']
    self.assertEqual(p['prep'],a['prep']);self.assertEqual(p['shap']['tabpfn_cl'],a['shap']['tabpfn_cl'])
    self.assertNotEqual(p['shap']['xgb_feddf_fl'],a['shap']['xgb_feddf_fl'])
  self.assertFalse(any('seed_46/order_' in n for n in g['nodes']))
 def test_retired_kernel_budgets_are_not_scheduled(self):
  _,c=self.configs();g=plan(c,'code','input')
  self.assertEqual(c['additional_experiments']['kernel_budgets'],[])
  for budget in [400,800]:
   self.assertFalse(any(f'/kernel_budget_{budget}/' in name for name in g['nodes']))
 def test_risk_no_outcome_selection_and_fixed_threshold(self):
  _,c=self.configs();g=plan(c,'code','input');nodes=[n for n in g['nodes'].values() if n['kind']=='risk_select']
  self.assertEqual(len(nodes),12)
  for n in nodes:self.assertEqual(n['params']['threshold'],0.5);self.assertEqual(n['params']['max_patients'],300)
if __name__=='__main__':unittest.main()
