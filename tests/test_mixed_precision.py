import unittest
from unittest.mock import patch,MagicMock
from revision.experiment_plan import configuration,plan
from revision.config import validate
from revision.models import teacher

class MixedPrecisionTests(unittest.TestCase):
    def test_both_precision_settings_validate(self):
        for precision in ['float32','autocast']:
            c=configuration();c['training']['teacher_precision']=precision;validate(c)

    def test_invalid_precision_and_cpu_autocast_rejected(self):
        c=configuration();c['training']['teacher_precision']='float16'
        with self.assertRaises(AssertionError):validate(c)
        c['training']['teacher_precision']='autocast';c['training']['teacher_device']='cpu'
        with self.assertRaises(AssertionError):validate(c)

    def test_constructor_receives_selected_precision(self):
        import torch
        for precision,expected in [('float32',torch.float32),('autocast','autocast')]:
            c=configuration();c['training']['teacher_precision']=precision
            with patch('revision.teacher_cache.CachedTabPFNClassifier',return_value=MagicMock()) as factory:
                teacher(c,42)
                self.assertEqual(factory.call_args.kwargs['inference_precision'],expected)

    def test_precision_changes_teacher_student_and_shap_identity(self):
        c=configuration();a=plan(c,'code','input',[]);c['training']['teacher_precision']='autocast';b=plan(c,'code','input',[])
        for ds in c['datasets']:
            for name in ['teacher/0','teacher/1','model/xgb_distilled_cl','model/xgb_feddf_fl','shap/tabpfn_cl','shap/tabpfn_cl/patients_0000']:
                self.assertNotEqual(a['nodes'][ds+'/base/'+name]['key'],b['nodes'][ds+'/base/'+name]['key'])
            for name in ['prepare','model/lightgbm_cl','model/xgboost_fl']:
                self.assertEqual(a['nodes'][ds+'/base/'+name]['key'],b['nodes'][ds+'/base/'+name]['key'])

if __name__=='__main__':unittest.main()
