import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from revision.experiment_plan import configuration,plan
from revision.task_store import Store
from revision.experiment_tasks import perform
from revision.explanation_metrics import compare
from revision.experiment_statistics import explanation_bootstrap
from copy import deepcopy

class ExperimentTests(unittest.TestCase):
    def test_plan_no_crossing_and_all_teacher_shap(self):
        c=configuration();g=plan(c,'code','input');nodes=g['nodes']
        self.assertEqual(g['seeds'],[42,46,47]);self.assertEqual(g['orders'],['1234','4321','2413'])
        for ds in c['datasets']:
            for seed in [46,47]:
                n=nodes[f'{ds}/seed_{seed}/shap/tabpfn_cl'];self.assertEqual((n['params']['bg'],n['params']['n'],n['params']['seed']),(100,200,71))
            order_nodes=[n for name,n in nodes.items() if name.startswith(ds+'/order_')]
            self.assertFalse(any(n['kind']=='teacher' or n['params'].get('model_id')=='tabpfn_cl' for n in order_nodes))
            context_nodes=[n for name,n in nodes.items() if name.startswith(ds+'/context_')]
            self.assertEqual(sum(n['kind']=='teacher' for n in context_nodes),4)
            self.assertEqual(sum(n['kind']=='student' for n in context_nodes),1)
            self.assertFalse(any(n['kind']=='tree' for n in context_nodes))

    def test_atomic_cache_corruption_and_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            s=Store(d);spec={'a':1};calls=[]
            s.get(spec,lambda out:calls.append(1) or {'v':2});self.assertEqual(s.get(spec,lambda out:1),{'v':2});self.assertEqual(calls,[1])
            from revision.io import hash_obj
            (s.directory(hash_obj(spec))/'result.pkl').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'손상'):s.load(hash_obj(spec))

    def test_irrelevant_shap_size_does_not_invalidate_training(self):
        c=configuration();a=plan(c,'code','input');c['explanation']['patient_sizes']=[100,200,400];b=plan(c,'code','input')
        for name,node in a['nodes'].items():
            if node['kind'] in ('tree','teacher','student'):self.assertEqual(node['key'],b['nodes'][name]['key'])
        c['training']['learning_rate']=.1;changed=plan(c,'code','input')
        self.assertNotEqual(a['nodes']['mimiciii/base/model/xgboost_cl']['key'],changed['nodes']['mimiciii/base/model/xgboost_cl']['key'])

    def prepared(self,s,c):
        g=plan(c,'code','input',[]);co=g['nodes']['mimiciii/cohort'];r=s.get(co['spec'],lambda out:perform(co,[],c,s,out))
        n=g['nodes']['mimiciii/base/prepare'];p=s.get(n['spec'],lambda out:perform(n,[r],c,s,out));return g,p

    def test_cyclic_checkpoint_resume_matches_uninterrupted(self):
        c=configuration('smoke',True);c['datasets']=['mimiciii'];c['training']['rounds']=2
        with tempfile.TemporaryDirectory() as d:
            s=Store(d);g,p=self.prepared(s,c);n=g['nodes']['mimiciii/base/model/xgboost_fl']
            import revision.experiment_tasks as tasks
            original=tasks._booster;calls=[]
            def interrupt(*a,**kw):
                calls.append(1)
                if len(calls)==3:raise KeyboardInterrupt()
                return original(*a,**kw)
            with patch.object(tasks,'_booster',side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):s.get(n['spec'],lambda out:perform(n,[p],c,s,out))
            continued=[]
            with patch.object(tasks,'_booster',side_effect=lambda *a,**kw:continued.append(1) or original(*a,**kw)):
                result=s.get(n['spec'],lambda out:perform(n,[p],c,s,out))
            self.assertEqual(len(continued),6) # two completed of eight client updates preserved
            with tempfile.TemporaryDirectory() as clean:
                other=Store(clean);straight=other.get(n['spec'],lambda out:perform(n,[p],c,other,out))
                np.testing.assert_allclose(result['predictor'].predict(p['xt']),straight['predictor'].predict(p['xt']),atol=1e-12)

    def test_kernel_patient_prefix_increment_and_resume(self):
        c=configuration('smoke',True);c['datasets']=['mimiciii']
        with tempfile.TemporaryDirectory() as d:
            s=Store(d);g,p=self.prepared(s,c);tn=g['nodes']['mimiciii/base/model/lightgbm_cl'];m=s.get(tn['spec'],lambda out:perform(tn,[p],c,s,out))
            sn=g['nodes']['mimiciii/base/shap/lightgbm_cl'];sn['params']['n']=3
            from revision.io import hash_obj
            sn['spec']['params']=sn['params'];sn['key']=hash_obj(sn['spec'])
            first=s.get(sn['spec'],lambda out:perform(sn,[m,p],c,s,out));self.assertEqual(len(first['row_keys']),3)
            import revision.shap_runner as runner
            original=runner.explain;calls=[]
            sn2=json.loads(json.dumps(sn));sn2['params']['n']=5;sn2['spec']['params']=sn2['params'];sn2['key']=hash_obj(sn2['spec'])
            with patch.object(runner,'explain',side_effect=lambda *a,**kw:calls.append(1) or original(*a,**kw)):
                second=s.get(sn2['spec'],lambda out:perform(sn2,[m,p],c,s,out))
            self.assertEqual(len(calls),2);self.assertEqual(first['row_keys'],second['row_keys'][:3])
            np.testing.assert_array_equal(first['values'],second['values'][:3])
            with tempfile.TemporaryDirectory() as clean:
                other=Store(clean);straight=other.get(sn2['spec'],lambda out:perform(sn2,[m,p],c,other,out))
                np.testing.assert_allclose(second['values'],straight['values'],atol=1e-12)

    def test_bootstrap_local_precompute_preserves_metrics(self):
        c=configuration('smoke',True);rng=np.random.default_rng(1);a=rng.normal(size=(6,8));b=rng.normal(size=(6,8));features=list(map(str,range(8)))
        _,local=compare(a,b,features,c);draw=np.array([0,1,1,5,3,3])
        expected,_=compare(a[draw],b[draw],features,c);actual,_=compare(a[draw],b[draw],features,c,local_precomputed=local.iloc[draw].reset_index(drop=True))
        for name in expected:np.testing.assert_allclose(expected[name],actual[name],equal_nan=True,atol=1e-12)

    def test_missing_only_csv_extracted_and_existing_csv_no_database(self):
        from revision.inputs import ensure
        from revision.io import write_json
        c=configuration()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);bundle=root/'inputs'/'bundle';bundle.mkdir(parents=True);(root/'checkpoints').mkdir();(root/'checkpoints'/'tabpfn-v2-classifier.ckpt').write_bytes(b'checkpoint')
            def metadata(path,datasets):
                write_json(path/'bundle_manifest.json',{'datasets':{ds:{'files':{}} for ds in datasets},'source_run_id':'test','source_runtime':{},'cohort_config':c['cohort']})
            metadata(bundle,c['datasets'])
            def check(path,config,ds):
                if ds not in json.loads((path/'bundle_manifest.json').read_text())['datasets']:raise KeyError(ds)
            with patch('revision.inputs.ROOT',root),patch('revision.inputs.validate_bundle',side_effect=check),patch('run_revision.execute') as execute:
                self.assertEqual(ensure(c,allow_database=True),bundle.resolve());execute.assert_not_called()
            metadata(bundle,['mimiciii','mimiciv'])
            def export(run,output,datasets):
                output.mkdir(parents=True);metadata(output,datasets);return output
            with patch('revision.inputs.ROOT',root),patch('revision.inputs.validate_bundle',side_effect=check),patch('run_revision.execute',return_value=root/'sql') as execute,patch('export_csv_bundle.export',side_effect=export):
                result=ensure(c,allow_database=True);self.assertEqual(execute.call_args.args[0]['datasets'],['eicu']);self.assertEqual(execute.call_args.args[1],'extract')
                self.assertEqual(set(json.loads((result/'bundle_manifest.json').read_text(encoding='utf-8'))['datasets']),set(c['datasets']))

    def test_missing_csv_no_database_access_reports_missing(self):
        from revision.inputs import ensure
        c=configuration()
        with tempfile.TemporaryDirectory() as d,patch('revision.inputs.ROOT',Path(d)),patch('run_revision.execute') as execute:
            with self.assertRaisesRegex(ValueError,'Missing verified CSV'):ensure(c,allow_database=False)
            execute.assert_not_called()

    def test_auto_resume_and_completed_run_no_restart(self):
        from revision.experiment_runner import resolve_run
        from revision.task_store import atomic_json
        c=configuration('smoke',True)
        with tempfile.TemporaryDirectory() as d,patch('revision.experiment_runner.ROOT',Path(d)),patch('revision.experiment_runner.runtime',return_value={}),patch('revision.experiment_runner.code_files',return_value={'code':'fixed'}):
            first=resolve_run(c,'input');self.assertEqual(first,resolve_run(c,'input'))
            m=json.loads((first/'manifest.json').read_text(encoding='utf-8'));m['state']='completed';atomic_json(first/'manifest.json',m)
            self.assertEqual(first,resolve_run(c,'input'));second=resolve_run(c,'input',new=True);self.assertNotEqual(first,second)
            third=resolve_run(c,'input',new=True)
            with self.assertRaisesRegex(ValueError,'여러 개'):resolve_run(c,'input')

    def test_cuda_device_visibility_one_two_four(self):
        from revision.experiment_runner import discover
        from contextlib import nullcontext
        from types import SimpleNamespace
        c=configuration()
        for count in [1,2,4]:
            with patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':','.join(str(i) for i in range(count-1,-1,-1))}),patch('torch.cuda.device_count',return_value=count),patch('torch.cuda.device',side_effect=lambda i:nullcontext()),patch('torch.cuda.mem_get_info',return_value=(40*1024**3,48*1024**3)),patch('torch.cuda.get_device_properties',return_value=SimpleNamespace(name='A6000')):
                self.assertEqual([d['token'] for d in discover(c)],[str(i) for i in range(count-1,-1,-1)])

    def test_identical_realized_context_reuses_teacher(self):
        c=configuration('smoke',True);c['datasets']=['mimiciii']
        with tempfile.TemporaryDirectory() as d:
            s=Store(d);g,p=self.prepared(s,c);n=deepcopy(g['nodes']['mimiciii/base/teacher/1'])
            from revision.io import hash_obj
            import revision.experiment_tasks as tasks
            original=tasks.teacher;calls=[]
            with patch.object(tasks,'teacher',side_effect=lambda *a,**kw:calls.append(1) or original(*a,**kw)):
                n['params']['cap']=10000;n['spec']['params']=n['params'];n['key']=hash_obj(n['spec'])
                a=s.get(n['spec'],lambda out:perform(n,[p],c,s,out))
                n2=deepcopy(n);n2['params']['cap']=5000;n2['spec']['params']=n2['params'];n2['key']=hash_obj(n2['spec'])
                b=s.get(n2['spec'],lambda out:perform(n2,[p],c,s,out))
            self.assertEqual(calls,[1]);self.assertEqual(a['effective_teacher_key'],b['effective_teacher_key'])
            np.testing.assert_array_equal(a['soft'],b['soft']);self.assertEqual(b['metadata']['configured_cap'],5000)

    def test_identical_soft_targets_share_student_and_predictions(self):
        c=configuration('smoke',True);c['datasets']=['mimiciii']
        with tempfile.TemporaryDirectory() as d:
            s=Store(d);g,p=self.prepared(s,c);node=deepcopy(g['nodes']['mimiciii/base/model/xgb_feddf_fl'])
            pub=p['aligned'][p['aligned'].partition.eq('dpub')];soft=np.linspace(.1,.9,len(pub))
            from revision.io import hash_obj
            from xgboost import XGBRegressor
            fit=XGBRegressor.fit;calls=[]
            def tracked(obj,*a,**kw):calls.append(1);return fit(obj,*a,**kw)
            with patch.object(XGBRegressor,'fit',tracked):
                a=s.get(node['spec'],lambda out:perform(node,[p]+[{'soft':soft}]*4,c,s,out))
                other=deepcopy(node);other['spec']['deps']=[node['spec']['deps'][0]]+['changed_teacher']*4;other['key']=hash_obj(other['spec'])
                b=s.get(other['spec'],lambda out:perform(other,[p]+[{'soft':soft}]*4,c,s,out))
            self.assertEqual(calls,[1]);self.assertEqual(a['effective_model_key'],b['effective_model_key'])
            n=deepcopy(g['nodes']['mimiciii/base/predict/xgb_feddf_fl']);s.get(n['spec'],lambda out:perform(n,[a,p],c,s,out))
            n2=deepcopy(n);n2['spec']['deps'][0]=other['key'];n2['key']=hash_obj(n2['spec'])
            with patch('revision.models.Predictor.predict',side_effect=AssertionError('duplicate prediction')):
                s.get(n2['spec'],lambda out:perform(n2,[b,p],c,s,out))

if __name__=='__main__':unittest.main()
