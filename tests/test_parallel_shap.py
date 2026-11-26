import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from revision.experiment_plan import configuration,plan
from revision.experiment_tasks import perform
from revision.task_store import Store
from revision.io import hash_obj

class ParallelShapTests(unittest.TestCase):
    def test_worker_reuses_only_identical_teacher_and_bounds_cache(self):
        from revision import experiment_tasks as tasks
        from unittest.mock import MagicMock
        c=configuration();tasks._teacher_worker_cache.clear()
        info={'index':0,'init_seed':42,'features':['x'],'x':np.array([[1.],[2.]]),'y':np.array([0,1]),'metadata':{}}
        with patch.object(tasks,'teacher',side_effect=lambda *a:MagicMock()) as factory:
            first=tasks.load_model({'teacher':info},c)
            self.assertIs(first,tasks.load_model({'teacher':info},c));self.assertEqual(factory.call_count,1)
            changed={**info,'x':np.array([[1.],[3.]])}
            self.assertIsNot(first,tasks.load_model({'teacher':changed},c));self.assertEqual(factory.call_count,2)
            self.assertEqual(len(tasks._teacher_worker_cache),1)
        tasks._teacher_worker_cache.clear()

    def fixture(self,s):
        c=configuration('smoke',True);c['datasets']=['mimiciii'];c['execution']['shap_patients_per_task']=2
        g=plan(c,'code','input',[])
        results={}
        for name in ['mimiciii/cohort','mimiciii/base/prepare','mimiciii/base/teacher/0']:
            node=g['nodes'][name];dep=[results[d] for d in node['deps']]
            results[name]=s.get(node['spec'],lambda out:perform(node,dep,c,s,out))
        return c,g,results

    def test_shards_reverse_order_equal_serial_and_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            s=Store(Path(d)/'parallel');c,g,r=self.fixture(s)
            aggregate=g['nodes']['mimiciii/base/shap/tabpfn_cl'];shards=[g['nodes'][n] for n in aggregate['deps'][2:]]
            self.assertEqual([(n['params']['start'],n['params']['stop']) for n in shards],[(0,2),(2,4)])
            for node in reversed(shards):
                r[node['name']]=s.get(node['spec'],lambda out:perform(node,[r[x] for x in node['deps']],c,s,out))
            with patch('revision.experiment_tasks.load_model',side_effect=AssertionError('aggregate retrained teacher')):
                result=s.get(aggregate['spec'],lambda out:perform(aggregate,[r[x] for x in aggregate['deps']],c,s,out))
            serial=json.loads(json.dumps(aggregate));serial['deps']=serial['deps'][:2];serial['spec']['deps']=serial['spec']['deps'][:2];serial['key']=hash_obj(serial['spec'])
            other=Store(Path(d)/'serial')
            expected=other.get(serial['spec'],lambda out:perform(serial,[r[x] for x in serial['deps']],c,other,out))
            np.testing.assert_array_equal(result['values'],expected['values'])
            self.assertEqual(result['row_keys'],expected['row_keys'])
            for node in shards:
                with patch('revision.experiment_tasks.load_model',side_effect=AssertionError('committed shard rerun')):
                    s.get(node['spec'],lambda out:perform(node,[r[x] for x in node['deps']],c,s,out))

    def test_interruption_preserves_each_patient(self):
        with tempfile.TemporaryDirectory() as d:
            s=Store(d);c,g,r=self.fixture(s);name='mimiciii/base/shap/tabpfn_cl/patients_0000';node=g['nodes'][name]
            from revision import shap_runner
            original=shap_runner.explain;calls=[]
            def interrupted(*a,**kw):
                calls.append(1)
                if len(calls)==2:raise KeyboardInterrupt()
                return original(*a,**kw)
            dep=[r[x] for x in node['deps']]
            with patch.object(shap_runner,'explain',side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):s.get(node['spec'],lambda out:perform(node,dep,c,s,out))
            resumed=[]
            with patch.object(shap_runner,'explain',side_effect=lambda *a,**kw:resumed.append(1) or original(*a,**kw)):
                result=s.get(node['spec'],lambda out:perform(node,dep,c,s,out))
            self.assertEqual(resumed,[1]);self.assertEqual(len(result['row_keys']),2)

    def test_default_plan_multi_gpu_work_preserves_science(self):
        c=configuration();g=plan(c,'code','input',[])
        for ds in c['datasets']:
            parent=g['nodes'][f'{ds}/base/shap/tabpfn_cl']
            self.assertFalse(parent['gpu']);shards=[g['nodes'][n] for n in parent['deps'][2:]]
            self.assertEqual(sum(n['params']['stop']-n['params']['start'] for n in shards),200)
            self.assertTrue(all(n['gpu'] and n['params']['bg']==100 and n['params']['kernel_nsamples']==200 for n in shards))
        # All GPU slots can pick independent shards from a single cohort.
        self.assertGreaterEqual(len(g['nodes']['mimiciii/base/shap/tabpfn_cl']['deps'][2:]),4)

    def test_reused_explainer_equals_fresh_patient_rng(self):
        with tempfile.TemporaryDirectory() as d:
            s=Store(d);c,g,r=self.fixture(s)
            from revision.experiment_tasks import load_model
            from revision.shap_runner import explain,prepare_explainer
            p=r['mimiciii/base/prepare'];m=load_model(r['mimiciii/base/teacher/0'],c);bx=p['xt'].iloc[:4];xs=p['xt'].iloc[6:9]
            prepared=prepare_explainer(m,bx)
            for i,seed in enumerate([711,712,713]):
                fresh,_=explain(m,bx,xs.iloc[[i]],c,seed)
                reused,_=explain(m,bx,xs.iloc[[i]],c,seed,prepared=prepared)
                np.testing.assert_array_equal(fresh,reused)

if __name__=='__main__':unittest.main()
