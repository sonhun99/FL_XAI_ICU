import unittest
from unittest.mock import patch
from contextlib import nullcontext
from types import SimpleNamespace
from copy import deepcopy
from revision.config import defaults
from revision.coordinator import slots, merge, run
from revision.fixture import make
from revision.io import ROOT
from run_revision import execute

class CoordinatorTests(unittest.TestCase):
    def test_all_sql_inputs_must_finish_before_partition(self):
        c=defaults('smoke');c['source']='database';c['teacher_backend']='fixture_logistic'
        seen=[]
        def extraction(ds,config,out):
            seen.append(ds)
            if ds=='eicu':raise RuntimeError('SQL failure before training')
            return make(ds,640)
        with patch('run_revision.extract',side_effect=extraction),patch('run_revision.partition') as partition,patch('run_revision.prepare') as prepare:
            with self.assertRaisesRegex(RuntimeError,'SQL failure'):execute(c,'split')
            self.assertEqual(seen,['mimiciii','mimiciv','eicu'])
            partition.assert_not_called();prepare.assert_not_called()

    def test_missing_csv_blocks_gpu_and_worker_dispatch(self):
        c=defaults('full')
        with patch('revision.coordinator.ensure',side_effect=ValueError('Missing eicu CSV')),patch('revision.coordinator.slots') as devices,patch('revision.coordinator.spawn') as spawn:
            with self.assertRaisesRegex(ValueError,'Missing eicu'):run(c,allow_database=False)
            devices.assert_not_called();spawn.assert_not_called()

    def test_two_gpus_preserve_inherited_visibility_mapping(self):
        c=defaults('full')
        with patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':'1,0'}),patch('torch.cuda.device_count',return_value=2),patch('torch.cuda.get_device_properties',return_value=SimpleNamespace(name='RTX A6000')),patch('torch.cuda.device',side_effect=lambda i:nullcontext()),patch('torch.cuda.mem_get_info',return_value=(40*1024**3,48*1024**3)):
            result=slots(c,'all')
        self.assertEqual([s['token'] for s in result],['1','0'])
        self.assertEqual(len(result),2)

    def test_one_gpu_yields_one_worker_slot(self):
        c=defaults('full')
        with patch.dict('os.environ',{},clear=True),patch('torch.cuda.device_count',return_value=1),patch('torch.cuda.get_device_properties',return_value=SimpleNamespace(name='RTX 4090')),patch('torch.cuda.device',side_effect=lambda i:nullcontext()),patch('torch.cuda.mem_get_info',return_value=(22*1024**3,24*1024**3)):
            self.assertEqual(len(slots(c,'all')),1)

    def test_busy_gpu_does_not_silently_reduce_context(self):
        c=defaults('full');before=deepcopy(c)
        with patch('torch.cuda.device_count',return_value=1),patch('torch.cuda.get_device_properties',return_value=SimpleNamespace(name='RTX 4090')),patch('torch.cuda.device',side_effect=lambda i:nullcontext()),patch('torch.cuda.mem_get_info',return_value=(4*1024**3,24*1024**3)):
            with self.assertRaisesRegex(ValueError,'headroom'):slots(c,'all')
        self.assertEqual(c,before)

    def test_missing_cohort_blocks_aggregate_completion(self):
        c=defaults('full')
        with self.assertRaisesRegex(ValueError,'Missing or duplicate'):merge(ROOT,c,[])

    def test_duplicate_cohort_blocks_aggregate_completion(self):
        c=defaults('full');c['datasets']=['mimiciv']
        repeated=[{'task':('mimiciv','all')},{'task':('mimiciv','all')}]
        with self.assertRaisesRegex(ValueError,'Missing or duplicate'):merge(ROOT,c,repeated)

class CsvModeCliTests(unittest.TestCase):
    def test_csv_mode_cannot_run_database_audit(self):
        from run_revision import main
        with patch('sys.argv',['run_revision.py','--profile','smoke','--source','csv','--stage','audit']),patch('run_revision.execute') as execute:
            with self.assertRaises(SystemExit):main()
            execute.assert_not_called()

    def test_fixture_mode_never_reads_clinical_cache(self):
        from run_revision import main
        with patch('sys.argv',['run_revision.py','--profile','smoke','--source','fixture','--fixture-teacher','--cpu-workers','2']),patch('run_revision.execute') as execute,patch('revision.coordinator.run') as coordinated:
            main();execute.assert_called_once();coordinated.assert_not_called()

if __name__=='__main__':unittest.main()
