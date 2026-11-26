import json
import tempfile
import unittest
from pathlib import Path
from copy import deepcopy
from revision.io import ROOT
from revision.csv_input import load_csv
from revision.config import validate
from export_csv_bundle import export

class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bundles = [p.parent for p in (ROOT/'inputs').rglob('bundle_manifest.json') if 'mimiciii' in json.loads(p.read_text(encoding='utf-8'))['datasets']]
        if not bundles: raise unittest.SkipTest('Real audited CSV bundle required')
        cls.bundle = bundles[-1]
        cls.config = json.loads((ROOT/'configs/full.json').read_text(encoding='utf-8'))
        cls.config.update(source='csv',csv_bundle=str(cls.bundle),datasets=['mimiciii'])

    def test_changed_training_seed_does_not_require_new_sql(self):
        c = deepcopy(self.config); c['training']['seeds'][0] = 999
        frame=load_csv('mimiciii',c,None)
        self.assertEqual(len(frame),44697)

    def test_changed_cohort_is_rejected(self):
        c = deepcopy(self.config); c['cohort']['minimum_age'] = 18
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):load_csv('mimiciii',c,Path(d))

    def test_corrupted_csv_is_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as d:
            bundle=Path(d)/'bundle';(bundle/'mimiciii').mkdir(parents=True)
            (bundle/'bundle_manifest.json').write_bytes((self.bundle/'bundle_manifest.json').read_bytes())
            (bundle/'mimiciii'/'extracted.csv').write_text('corrupted input',encoding='utf-8')
            c=deepcopy(self.config);c['csv_bundle']=str(bundle)
            with self.assertRaisesRegex(ValueError,'damaged or changed'):
                load_csv('mimiciii',c,Path(d)/'out')

    def test_research_cannot_use_fixture(self):
        c=deepcopy(self.config);c['source']='fixture'
        with self.assertRaises(AssertionError):validate(c)

    def test_missing_dataset_does_not_create_partial_export(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)/'run';run.mkdir()
            (run/'manifest.json').write_text(json.dumps({'config':{'source':'database'}}))
            out=Path(d)/'output'
            with self.assertRaisesRegex(ValueError,'not complete'):export(run,out,['mimiciv'])
            self.assertFalse(out.exists())

    def test_completed_sql_csv_survives_later_dataset_failure(self):
        from unittest.mock import patch
        from revision.fixture import make
        from revision.config import defaults
        from revision.database import render_extraction_sql
        from revision.io import save_frame,write_json,hash_frame,hash_obj
        frame=make('mimiciii',160);c=defaults('smoke');c['source']='database'
        with tempfile.TemporaryDirectory() as d:
            project=Path(d)/'project';run=project/'runs'/'interrupted_sql';src=run/'mimiciii'
            src.mkdir(parents=True);(project/'checkpoints').mkdir()
            (project/'checkpoints/tabpfn-v2-classifier.ckpt').write_bytes(b'unit-test checkpoint only')
            write_json(run/'manifest.json',{'source':'database','run_id':'unit_fixture_interrupted_sql',
                'config':c,'code_hash':'unit_fixture_only','config_hash':hash_obj(c),'runtime':{}})
            save_frame(src/'extracted.csv',frame)
            query=render_extraction_sql('mimiciii');(src/'executed_query.sql').write_text(query,encoding='utf-8')
            write_json(src/'extraction_manifest.json',{'dataset':'mimiciii','source':'database','query_hash':hash_obj(query),
                'untruncated':True,'parameters':{'limit':None},'rows':len(frame),'unique_stays':frame.stay_id.nunique(),
                'unique_patients':frame.patient_id.nunique(),'source_frame_hash':hash_frame(frame),
                'frame_dtypes':{k:str(v) for k,v in frame.dtypes.items()},'purpose':'validation_only'})
            for name in ['extraction_request.json','event_audit_semantics.json']:write_json(src/name,{'test_fixture':True})
            for name in ['feature_event_audit.csv','feature_event_summary.csv']:(src/name).write_text('synthetic_test_fixture_only\n')
            write_json(src/'source_audit/audit_manifest.json',{'status':'passed','purpose':'unit_fixture_only'})
            self.assertFalse((src/'cohort_audit.json').exists())
            out=Path(d)/'export'
            with patch('revision.database.connect',side_effect=AssertionError('SQL must not execute')):
                export(run,out,['mimiciii'])
                c.update(source='csv',csv_bundle=str(out))
                restored=load_csv('mimiciii',c,None)
            self.assertEqual(hash_frame(restored),hash_frame(frame))
            entry=json.loads((out/'bundle_manifest.json').read_text(encoding='utf-8'))['datasets']['mimiciii']
            self.assertTrue(entry['cohort_hash']);self.assertIn('interruption',entry['cohort_reference_origin'])
            self.assertFalse((src/'cohort_audit.json').exists())

if __name__=='__main__':unittest.main()
